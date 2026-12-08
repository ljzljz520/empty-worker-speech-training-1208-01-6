"""Tkinter batch viewer window.

Tkinter is imported lazily so every other module works on headless machines.
Long work (training groups, the 50-group stress run, audio playback) runs on
background threads and reports back through a thread-safe queue polled by the
Tk event loop.
"""

from __future__ import annotations

import queue
import threading

from . import audio
from .corpus import build_corpus, corpus_fingerprint
from .orchestrator import Orchestrator, SeatConfig

OPTIONS = ["空席", "1", "2", "3", "4", "5", "6", "7"]


def _parse_option(value: str) -> int | None:
    return None if value == "空席" else int(value)


class ViewerApp:
    def __init__(self, root, data_dir: str):
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.root = root
        self.data_dir = data_dir
        self.events: queue.Queue = queue.Queue()
        self.orch: Orchestrator | None = None
        self.last_results: dict[int, object] = {}
        self._group_counter = 0
        self._busy = False

        root.title("语音批次查看器 · 两席训练")
        self.seat_vars = [tk.StringVar(value="1"), tk.StringVar(value="空席")]
        self.step_vars = [tk.StringVar(value="0"), tk.StringVar(value="0")]
        self.info_vars = [tk.StringVar(value="未运行"), tk.StringVar(value="未运行")]
        self.pred_vars = [tk.StringVar(value="-"), tk.StringVar(value="-")]
        self.status_var = tk.StringVar(value="正在载入语料…")

        top = ttk.Frame(root, padding=8)
        top.grid(row=0, column=0, sticky="ew")
        ttk.Button(top, text="启动两席工作进程", command=self.start_workers).grid(
            row=0, column=0, padx=4
        )
        ttk.Button(top, text="运行一组", command=self.run_group).grid(
            row=0, column=1, padx=4
        )
        ttk.Button(top, text="连跑 50 组压测", command=self.run_stress).grid(
            row=0, column=2, padx=4
        )
        ttk.Label(top, textvariable=self.status_var).grid(row=0, column=3, padx=12)

        panels = ttk.Frame(root, padding=8)
        panels.grid(row=1, column=0, sticky="nsew")
        for seat in range(2):
            self._build_seat_panel(panels, seat)

        log_frame = ttk.LabelFrame(root, text="参数与日志", padding=4)
        log_frame.grid(row=2, column=0, sticky="nsew", padx=8, pady=4)
        self.log = tk.Text(log_frame, width=96, height=16, wrap="word")
        self.log.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(log_frame, command=self.log.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=scroll.set)

        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)
        root.after(100, self._drain_events)

        def boot_corpus():
            corpus = build_corpus(data_dir)
            self.events.put(
                ("status", f"语料就绪：{len(corpus)} 句，指纹 {corpus_fingerprint(corpus)}")
            )

        threading.Thread(target=boot_corpus, daemon=True).start()

    def _build_seat_panel(self, parent, seat: int) -> None:
        ttk = self.tk.ttk
        box = ttk.LabelFrame(parent, text=f"席位 {seat + 1}", padding=8)
        box.grid(row=0, column=seat, padx=6, sticky="nsew")
        ttk.Label(box, text="末批余数（1–7）或空席：").grid(row=0, column=0, sticky="w")
        ttk.OptionMenu(box, self.seat_vars[seat], self.seat_vars[seat].get(), *OPTIONS).grid(
            row=0, column=1, sticky="w"
        )
        ttk.Label(box, text="累计更新步号：").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Label(box, textvariable=self.step_vars[seat], font=("monospace", 14)).grid(
            row=1, column=1, sticky="w"
        )
        ttk.Label(box, textvariable=self.info_vars[seat], wraplength=380, justify="left").grid(
            row=2, column=0, columnspan=2, sticky="w"
        )
        ttk.Label(box, text="末句预测：").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Label(box, textvariable=self.pred_vars[seat]).grid(row=3, column=1, sticky="w")
        ttk.Button(
            box, text="试听末句录音", command=lambda s=seat: self.play_last(s)
        ).grid(row=4, column=0, columnspan=2, sticky="w", pady=4)
        parent.columnconfigure(seat, weight=1)

    def log_line(self, text: str) -> None:
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def start_workers(self) -> None:
        if self.orch is not None or self._busy:
            return
        self._busy = True
        self.status_var.set("正在启动两个工作进程…")

        def work():
            orch = Orchestrator(self.data_dir)
            ready = orch.start()
            self.events.put(("ready", orch, ready))

        threading.Thread(target=work, daemon=True).start()

    def _configs(self) -> tuple[SeatConfig, SeatConfig]:
        return tuple(SeatConfig(_parse_option(v.get())) for v in self.seat_vars)

    def run_group(self) -> None:
        if self.orch is None or self._busy:
            self.log_line("请先启动两席工作进程。")
            return
        self._busy = True
        cfgs = self._configs()
        self.status_var.set("训练中…")

        def work():
            group_id = self._group_counter
            self._group_counter += 1
            gr = self.orch.run_group(group_id, cfgs)
            self.events.put(("group", gr))

        threading.Thread(target=work, daemon=True).start()

    def run_stress(self) -> None:
        if self.orch is None or self._busy:
            self.log_line("请先启动两席工作进程。")
            return
        self._busy = True
        self.status_var.set("50 组连跑压测中…")

        def work():
            summary = self.orch.stress()
            self.events.put(("stress", summary))

        threading.Thread(target=work, daemon=True).start()

    def play_last(self, seat: int) -> None:
        res = self.last_results.get(seat)
        if res is None or not getattr(res, "last_wav", ""):
            self.log_line(f"席位 {seat + 1} 暂无可播放的末句（可能为空席）。")
            return

        def work():
            try:
                backend = audio.play(res.last_wav)
                self.events.put(("played", seat, res.last_wav, backend, None))
            except Exception as exc:  # surface playback failures in the log
                self.events.put(("played", seat, res.last_wav, None, str(exc)))

        threading.Thread(target=work, daemon=True).start()

    def _drain_events(self) -> None:
        try:
            while True:
                event = self.events.get_nowait()
                self._handle(event)
        except queue.Empty:
            pass
        self.root.after(100, self._drain_events)

    def _handle(self, event: tuple) -> None:
        kind = event[0]
        if kind == "status":
            self.status_var.set(event[1])
        elif kind == "ready":
            self.orch = event[1]
            self._busy = False
            for r in event[2]:
                self.log_line(f"工作进程就绪 pid={r['pid']} 核心={r['core']} 指纹={r['fingerprint']}")
            self.status_var.set("两席就绪")
        elif kind == "group":
            self._busy = False
            gr = event[1]
            self._render_group(gr)
            self.status_var.set(f"第 {gr.group_id} 组完成")
        elif kind == "stress":
            self._busy = False
            self._render_stress(event[1])
        elif kind == "played":
            _, seat, path, backend, error = event
            if error:
                self.log_line(f"席位 {seat + 1} 播放失败：{error}")
            else:
                self.log_line(f"席位 {seat + 1} 已播放 {path}（后端 {backend}）")

    def _render_group(self, gr) -> None:
        for seat, res in enumerate(gr.seats):
            self.last_results[seat] = res
            self.step_vars[seat].set(str(gr.cumulative_steps[seat]))
            if res.n_valid == 0:
                self.info_vars[seat].set("空席：本席无更新，步号保持原值")
                self.pred_vars[seat].set("-")
            else:
                self.info_vars[seat].set(
                    f"余数={res.remainder} 有效句={res.n_valid} 本组步数={res.steps}\n"
                    f"末损失={res.losses[-1]:.4f} 与参考更新最大差={res.max_abs_diff_vs_ref:.2e}"
                )
                self.pred_vars[seat].set(
                    f"句{res.last_utt_index} 真实标签={res.last_utt_label} 预测={res.last_pred}"
                )
            self.log_line(
                f"[组{gr.group_id}] 席{seat + 1} remainder={res.remainder} "
                f"steps={res.steps} cum={gr.cumulative_steps[seat]} "
                f"diff={res.max_abs_diff_vs_ref:.2e}"
            )
            self.log_line("  params[:6]=" + ", ".join(f"{v:+.5f}" for v in res.parameters[:6]))

    def _render_stress(self, s) -> None:
        for gr in s.group_results:
            self._render_group(gr)
        self.log_line("=" * 60)
        self.log_line(
            f"压测：{s.groups} 组，用时 {s.elapsed_s:.2f}s，"
            f"组间最长停顿 {s.max_pause_ms:.2f} ms（限 800 ms）"
        )
        self.log_line(f"参数与参考最大差 {s.max_param_diff:.3e}（限 0.0001）")
        self.log_line(f"两席皆空组步号保持原值：{s.empty_group_steps_unchanged}")
        self.log_line(f"结束后末句可播放：{s.wav_playable_after}（{s.last_wav}）")
        self.status_var.set("压测完成")


def main(data_dir: str) -> int:
    try:
        import tkinter as tk
    except ImportError:
        print(
            "当前环境没有 tkinter，无法打开窗口；可改用命令行验证：\n"
            "  python -m voicebatch.cli sweep\n"
            "  python -m voicebatch.cli stress\n"
            "  python -m voicebatch.cli empty"
        )
        return 2
    root = tk.Tk()
    ViewerApp(root, data_dir)
    root.mainloop()
    return 0
