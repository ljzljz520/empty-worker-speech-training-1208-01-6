"""Two-seat training orchestration: two long-lived worker processes.

Each seat is one persistent process pinned to its own core. Groups are pushed
in over queues without restarting processes, which keeps the gap between groups
small. An empty seat (``remainder=None`` with ``n_valid=0``) performs no
optimizer step and simply reports back, so its cumulative step number stays at
its previous value.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field

from . import BATCH_SIZE
from .audio import is_playable
from .corpus import build_corpus, corpus_fingerprint, valid_count_for_remainder
from .trainer import TrainResult, run as train_run


def _pin_to_core(core: int | None) -> int | None:
    if core is None or not hasattr(os, "sched_setaffinity"):
        return None
    try:
        os.sched_setaffinity(0, {core})
        return core
    except OSError:
        return None


def _worker_loop(task_q, result_q, data_dir: str, core: int | None) -> None:
    pinned = _pin_to_core(core)
    corpus = build_corpus(data_dir)
    result_q.put(
        {
            "kind": "ready",
            "pid": os.getpid(),
            "core": pinned,
            "fingerprint": corpus_fingerprint(corpus),
            "n": len(corpus),
        }
    )
    while True:
        task = task_q.get()
        if task is None:
            return
        group_id, seat, remainder, n_valid, epochs = task
        if n_valid == 0:
            # Empty seat: deliberately do no work that mutates the step count.
            result = train_run(corpus, None, 0, epochs)
        else:
            result = train_run(corpus, remainder, n_valid, epochs)
        result_q.put(
            {
                "kind": "result",
                "group_id": group_id,
                "seat": seat,
                "result": result,
            }
        )


@dataclass
class SeatConfig:
    """One training group's configuration for one seat."""

    remainder: int | None  # 1..7, or None for an empty seat

    @property
    def n_valid(self) -> int:
        if self.remainder is None:
            return 0
        return valid_count_for_remainder(self.remainder)


@dataclass
class GroupResult:
    group_id: int
    seats: list[TrainResult]
    cumulative_steps: list[int]
    max_diff: float
    done_at: float = 0.0


@dataclass
class StressSummary:
    groups: int
    max_pause_ms: float
    pauses_ms: list[float]
    max_param_diff: float
    final_cumulative_steps: list[int]
    empty_group_steps_unchanged: bool
    wav_playable_after: bool
    last_wav: str
    elapsed_s: float
    group_results: list[GroupResult] = field(default_factory=list)


class Orchestrator:
    def __init__(
        self,
        data_dir: str,
        cores: tuple[int | None, int | None] = (0, 1),
        orchestrator_cores: tuple[int, ...] = (2, 3),
    ):
        self.data_dir = data_dir
        self.cores = cores
        self._ctx = mp.get_context("spawn")
        self._task_qs = []
        self._result_q = None
        self._procs = []
        self._ready = []
        self.cumulative_steps = [0, 0]
        if hasattr(os, "sched_setaffinity") and orchestrator_cores:
            try:
                os.sched_setaffinity(0, set(orchestrator_cores))
            except OSError:
                pass

    def start(self) -> list[dict]:
        self._result_q = self._ctx.Queue()
        for seat in range(2):
            tq = self._ctx.Queue()
            p = self._ctx.Process(
                target=_worker_loop,
                args=(tq, self._result_q, self.data_dir, self.cores[seat]),
                name=f"voice-seat-{seat}",
            )
            p.start()
            self._procs.append(p)
            self._task_qs.append(tq)
        ready = []
        for _ in range(2):
            ready.append(self._result_q.get())
        ready.sort(key=lambda r: r["pid"])
        if ready[0]["fingerprint"] != ready[1]["fingerprint"]:
            raise RuntimeError("seats loaded different corpora")
        self._ready = ready
        return ready

    def run_group(
        self, group_id: int, configs: tuple[SeatConfig, SeatConfig], epochs: int = 2
    ) -> GroupResult:
        for seat, cfg in enumerate(configs):
            self._task_qs[seat].put(
                (group_id, seat, cfg.remainder, cfg.n_valid, epochs)
            )
        seats: list[TrainResult | None] = [None, None]
        for _ in range(2):
            msg = self._result_q.get()
            seats[msg["seat"]] = msg["result"]
        max_diff = max(r.max_abs_diff_vs_ref for r in seats)
        for seat in range(2):
            # Empty seats report steps == 0, so the cumulative value is untouched.
            self.cumulative_steps[seat] += seats[seat].steps
        return GroupResult(
            group_id=group_id,
            seats=seats,
            cumulative_steps=list(self.cumulative_steps),
            max_diff=max_diff,
        )

    def stress(
        self, groups: int = 50, epochs: int = 2, pause_budget_ms: float = 800.0
    ) -> StressSummary:
        configs = [self._stress_config(i) for i in range(groups)]
        # Identify the both-empty group before running.
        empty_idx = next(
            (
                i
                for i, cfgs in enumerate(configs)
                if all(c.remainder is None for c in cfgs)
            ),
            None,
        )

        pauses: list[float] = []
        results: list[GroupResult] = []
        max_diff = 0.0
        start = time.perf_counter()
        for i, cfgs in enumerate(configs):
            dispatch = time.perf_counter()
            gr = self.run_group(i, cfgs, epochs)
            # Pause = idle time between one group finishing and the next dispatch.
            if results:
                pauses.append((dispatch - results[-1].done_at) * 1000.0)
            gr.done_at = time.perf_counter()
            results.append(gr)
            max_diff = max(max_diff, gr.max_diff)
        elapsed = time.perf_counter() - start

        empty_ok = True
        if empty_idx is not None:
            steps_before_empty = (
                results[empty_idx - 1].cumulative_steps if empty_idx > 0 else [0, 0]
            )
            empty_ok = (
                results[empty_idx].cumulative_steps == steps_before_empty
                and results[empty_idx].seats[0].steps == 0
                and results[empty_idx].seats[1].steps == 0
            )

        last_wav = ""
        for seat in range(2):
            w = results[-1].seats[seat].last_wav
            if w:
                last_wav = w
        playable = bool(last_wav) and is_playable(last_wav)

        return StressSummary(
            groups=groups,
            max_pause_ms=max(pauses, default=0.0),
            pauses_ms=pauses,
            max_param_diff=max_diff,
            final_cumulative_steps=list(self.cumulative_steps),
            empty_group_steps_unchanged=empty_ok,
            wav_playable_after=playable,
            last_wav=last_wav,
            elapsed_s=elapsed,
            group_results=results,
        )

    @staticmethod
    def _stress_config(i: int) -> tuple[SeatConfig, SeatConfig]:
        """50-group scenario covering every remainder 1..7 plus empty seats."""
        if i == 39:  # both seats empty: step numbers must freeze
            return SeatConfig(None), SeatConfig(None)
        if i % 9 == 4:  # one seat empty, the other keeps training
            return SeatConfig(None), SeatConfig(1 + (i % (BATCH_SIZE - 1)))
        return (
            SeatConfig(1 + (i % (BATCH_SIZE - 1))),
            SeatConfig(1 + ((i * 3 + 2) % (BATCH_SIZE - 1))),
        )

    def stop(self) -> None:
        for tq in self._task_qs:
            tq.put(None)
        for p in self._procs:
            p.join(timeout=10)
        for p in self._procs:
            if p.is_alive():
                p.terminate()
        self._procs.clear()
        self._task_qs.clear()

    def __enter__(self) -> "Orchestrator":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
