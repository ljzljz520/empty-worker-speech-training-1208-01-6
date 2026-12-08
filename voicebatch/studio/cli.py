"""Command line interface for the recording-studio maintenance system.

Examples
--------
Run the full deterministic blind evaluation (12+12+12) and resource gates::

    python -m voicebatch.studio.cli blind

Analyze an arbitrary case directory (8x48 kHz WAVs + presence records)::

    python -m voicebatch.studio.cli run --case-dir /path/to/case --out report.json
    python -m voicebatch.studio.cli panel --case-dir /path/to/case

Stateful late-track staging (initial scan, then late recording arrival)::

    python -m voicebatch.studio.cli run --case-dir case/initial --state state.json
    python -m voicebatch.studio.cli arrive --state state.json --studio STUDIO-00 \\
        --device mic-3 --wav case/final/audio/track_02.wav
    python -m voicebatch.studio.cli tickets --state state.json

Duty officer actions::

    python -m voicebatch.studio.cli audition --ticket STUDIO-00-T0001 --state state.json
    python -m voicebatch.studio.cli dispatch --ticket STUDIO-00-T0001 --state state.json
    python -m voicebatch.studio.cli cancel --ticket STUDIO-00-T0002 --state state.json

Performance/memory gates::

    python -m voicebatch.studio.cli gate

Interactive HTTP panel::

    python -m voicebatch.studio.cli serve --case-dir /path/to/case
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from .evaluate import run_blind_evaluation, run_gates
from .reviewer import DutyOfficer, Reviewer
from .system import StudioSystem
from .types import LATENCY_BUDGET_MS, MEMORY_GROWTH_BUDGET_MIB


def _load_system(args: argparse.Namespace) -> StudioSystem:
    if getattr(args, "state", None) and os.path.exists(args.state):
        return StudioSystem.load_state(args.state, case_dir=getattr(args, "case_dir", None))
    system = StudioSystem()
    case_dir = getattr(args, "case_dir", None)
    if case_dir:
        system.load_root(case_dir)
    return system


def _save_state(system: StudioSystem, state: str | None) -> None:
    if state:
        system.save_state(state)


def _print_tickets(system: StudioSystem) -> None:
    for sid, rt in sorted(system.studios.items()):
        print(rt.panel.render_text())
        print()
        for t in sorted(rt.book.tickets.values(), key=lambda x: x.seq):
            lost = f"{t.lost_at:8.3f}s" if t.lost_at is not None else "     -  "
            print(
                f"  {t.ticket_id:<22} {t.device_id:<10} ch{(t.channel if t.channel is not None else -1) + 1:d} "
                f"{t.kind:<16} [{t.status_zh}] 失联={lost} 建议={t.suggested_class or '-'}"
            )
        print(f"  台账汇总: {json.dumps(rt.book.summary(), ensure_ascii=False)}")
        print()


def cmd_blind(args: argparse.Namespace) -> int:
    report = run_blind_evaluation(
        root=args.root,
        n_each=args.n_each,
        duration_s=args.duration,
        seed=args.seed,
        regenerate=args.force,
        run_gates_flag=not args.no_gates,
    )
    print(report.to_text())
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report.to_dict(), fh, ensure_ascii=False, indent=2)
        print(f"\n报告已写入 {args.json}")
    elif args.root is None:
        print(f"\n盲测语料目录: {report.root}")
    return 0 if report.passed else 1


def cmd_run(args: argparse.Namespace) -> int:
    if not args.case_dir:
        print("run 需要 --case-dir", file=sys.stderr)
        return 2
    system = _load_system(args)
    scans = system.scan_all()
    if args.adjudicate:
        for rt in system.studios.values():
            DutyOfficer(rt.book, officer=args.officer_name).auto_adjudicate_all()
    _save_state(system, args.state)
    report: dict[str, Any] = {
        "case_dir": os.path.abspath(args.case_dir),
        "studios": {
            sid: {
                "scan": scans[sid],
                "panel": rt.panel.snapshot(),
                "tickets": [t.to_dict() for t in sorted(rt.book.tickets.values(), key=lambda x: x.seq)],
                "summary": rt.book.summary(),
            }
            for sid, rt in sorted(system.studios.items())
        },
    }
    out = args.out or "studio_report.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    _print_tickets(system)
    print(f"报告已写入 {os.path.abspath(out)}")
    if args.state:
        print(f"状态已保存 {os.path.abspath(args.state)}")
    return 0


def cmd_arrive(args: argparse.Namespace) -> int:
    if not args.state or not os.path.exists(args.state):
        print("arrive 需要已存在的 --state（先运行 run --state）", file=sys.stderr)
        return 2
    system = StudioSystem.load_state(args.state)
    rt = system.studios.get(args.studio)
    if rt is None:
        print(f"状态中没有棚 {args.studio}；现有: {list(system.studios)}", file=sys.stderr)
        return 2
    result = rt.ingest_recording(args.device, args.wav, arrived_at=args.arrived_at)
    system.save_state(args.state)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    _print_tickets(system)
    return 0


def cmd_tickets(args: argparse.Namespace) -> int:
    system = _load_system(args)
    if args.case_dir and not args.state:
        system.scan_all()
    _print_tickets(system)
    return 0


def _find_ticket(system: StudioSystem, ticket_id: str):
    for rt in system.studios.values():
        t = rt.book.get(ticket_id)
        if t is not None:
            return rt, t
    return None, None


def cmd_audition(args: argparse.Namespace) -> int:
    system = _load_system(args)
    if args.case_dir and not args.state:
        system.scan_all()
    rt, ticket = _find_ticket(system, args.ticket)
    if ticket is None:
        print(f"工单不存在: {args.ticket}", file=sys.stderr)
        return 2
    out_dir = os.path.dirname(os.path.abspath(args.out)) if args.out else None
    clip_path = args.out or os.path.join(out_dir or ".", f"{ticket.ticket_id}_audition.wav")
    aud = Reviewer(out_dir=out_dir).audition(
        rt.book, args.ticket, before_s=args.before, after_s=args.after, out_dir=out_dir
    )
    if args.out:
        import shutil

        shutil.copyfile(aud.path, args.out)
        aud.path = os.path.abspath(args.out)
    _save_state(system, args.state)
    print(json.dumps(aud.to_dict(), ensure_ascii=False, indent=2))
    print(f"试听片段: {aud.path}")
    print(f"判别建议: {aud.verdict_hint} — {aud.verdict_reason}")
    return 0


def _decide(args: argparse.Namespace, action: str) -> int:
    system = _load_system(args)
    rt, ticket = _find_ticket(system, args.ticket)
    if ticket is None:
        print(f"工单不存在: {args.ticket}", file=sys.stderr)
        return 2
    officer = DutyOfficer(rt.book, officer=args.officer or "值班员")
    updated = officer.decide(args.ticket, action, note=args.note or "", audition=False)
    _save_state(system, args.state)
    print(json.dumps({"ticket_id": updated.ticket_id, "status": updated.status,
                      "status_zh": updated.status_zh, "decision": updated.decision},
                     ensure_ascii=False, indent=2))
    return 0


def cmd_dispatch(args: argparse.Namespace) -> int:
    return _decide(args, "dispatch")


def cmd_cancel(args: argparse.Namespace) -> int:
    return _decide(args, "cancel")


def cmd_panel(args: argparse.Namespace) -> int:
    system = _load_system(args)
    if args.case_dir and not args.state:
        system.scan_all()
    for sid, rt in sorted(system.studios.items()):
        if args.studio and sid != args.studio:
            continue
        print(rt.panel.render_text())
        print()
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    report = run_gates()
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    print(
        f"\n门禁: 定位延迟 max={report.latency_max_ms:.2f}ms <= {LATENCY_BUDGET_MS:.0f}ms "
        f"-> {'PASS' if report.latency_ok else 'FAIL'}"
    )
    print(
        f"      20分钟常驻增量={report.memory_delta_mib:.1f}MiB <= {MEMORY_GROWTH_BUDGET_MIB:.0f}MiB "
        f"-> {'PASS' if report.memory_ok else 'FAIL'}"
    )
    return 0 if report.passed else 1


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve

    if not getattr(args, "state", None) and not getattr(args, "case_dir", None):
        print("serve 需要 --case-dir 或已保存的 --state", file=sys.stderr)
        return 2
    system = _load_system(args)
    system.scan_all()
    httpd = serve(system, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"值班面板已启动: {url}  (Ctrl+C 停止)")
    try:
        while True:
            try:
                import time

                time.sleep(1)
            except KeyboardInterrupt:
                break
    finally:
        httpd.shutdown()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m voicebatch.studio.cli",
        description="录音棚轨道录音 + 设备在场记录 -> 检修单 / 试听裁定 / 派修撤单",
    )
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("blind", help="生成并跑 12+12+12 盲测与性能/内存门禁")
    b.add_argument("--root", default=None, help="语料根目录（默认临时目录）")
    b.add_argument("--n-each", type=int, default=12)
    b.add_argument("--duration", type=float, default=3.0)
    b.add_argument("--seed", type=int, default=20261208)
    b.add_argument("--force", action="store_true", help="忽略已有索引重新生成")
    b.add_argument("--json", default=None, help="把评分报告写入 JSON")
    b.add_argument("--no-gates", action="store_true")
    b.set_defaults(func=cmd_blind)

    r = sub.add_parser("run", help="扫描用例目录，检测并开单/对账")
    r.add_argument("--case-dir", required=True)
    r.add_argument("--state", default=None, help="状态文件（跨调用保留工单）")
    r.add_argument("--out", default=None, help="JSON 报告路径（默认 studio_report.json）")
    r.add_argument("--adjudicate", action="store_true", help="按证据自动派修/撤单")
    r.add_argument("--officer-name", default="盲测值班员")
    r.set_defaults(func=cmd_run)

    a = sub.add_parser("arrive", help="登记并分析迟回的正常录音，解除本机误报")
    a.add_argument("--state", required=True)
    a.add_argument("--studio", required=True)
    a.add_argument("--device", required=True)
    a.add_argument("--wav", required=True)
    a.add_argument("--arrived-at", type=float, default=None)
    a.set_defaults(func=cmd_arrive)

    t = sub.add_parser("tickets", help="列出工单与面板状态")
    t.add_argument("--case-dir", default=None)
    t.add_argument("--state", default=None)
    t.set_defaults(func=cmd_tickets)

    au = sub.add_parser("audition", help="切出异常前后试听片段")
    au.add_argument("--ticket", required=True)
    au.add_argument("--case-dir", default=None)
    au.add_argument("--state", default=None)
    au.add_argument("--out", default=None)
    au.add_argument("--before", type=float, default=2.0)
    au.add_argument("--after", type=float, default=2.0)
    au.set_defaults(func=cmd_audition)

    d = sub.add_parser("dispatch", help="值班员决定派修")
    d.add_argument("--ticket", required=True)
    d.add_argument("--case-dir", default=None)
    d.add_argument("--state", default=None)
    d.add_argument("--officer", default="值班员")
    d.add_argument("--note", default="")
    d.set_defaults(func=cmd_dispatch)

    c = sub.add_parser("cancel", help="值班员决定撤单")
    c.add_argument("--ticket", required=True)
    c.add_argument("--case-dir", default=None)
    c.add_argument("--state", default=None)
    c.add_argument("--officer", default="值班员")
    c.add_argument("--note", default="")
    c.set_defaults(func=cmd_cancel)

    pa = sub.add_parser("panel", help="打印文本面板")
    pa.add_argument("--case-dir", default=None)
    pa.add_argument("--state", default=None)
    pa.add_argument("--studio", default=None)
    pa.set_defaults(func=cmd_panel)

    g = sub.add_parser("gate", help="运行 350ms 延迟与 80MiB 内存门禁")
    g.set_defaults(func=cmd_gate)

    s = sub.add_parser("serve", help="启动 HTTP 值班面板")
    s.add_argument("--case-dir", default=None, help="用例目录（与 --state 至少给一个）")
    s.add_argument("--state", default=None)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
