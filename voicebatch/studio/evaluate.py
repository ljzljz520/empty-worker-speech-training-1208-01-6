"""End-to-end blind evaluation and the two resource gates.

Scoring mirrors the task's acceptance contract:

* 12 ``unplug`` segments -> one DISPATCHED ticket per affected device whose
  ``lost_at`` matches the ground-truth unplug time within ``TIME_TOL_S``;
* 12 ``present_silence`` segments -> the candidate ticket is cancelled after
  audition/adjudication and nothing is dispatched;
* 12 ``late_track`` segments -> the initial local false alarm is cleared once
  the normal late recording is ingested;
* the multi-studio fixture proves closing other studios' tracks never changes
  this studio's ledger;
* the 8 x 48 kHz detection->panel localization tick stays <= 350 ms and the
  20-minute-equivalent streaming run grows RSS by at most 80 MiB.
"""

from __future__ import annotations

import gc
import os
import resource
import tempfile
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from . import wavio
from .blindcorpus import generate_blind_case
from .detector import TrackMonitor
from .reviewer import DutyOfficer
from .system import AudioSource, StudioSystem
from .types import (
    BLIND_EACH,
    LATENCY_BUDGET_MS,
    MEMORY_GROWTH_BUDGET_MIB,
    GateReport,
    TicketStatus,
)

TIME_TOL_S = 0.25
MIB = 1024.0 * 1024.0


@dataclass
class SegmentOutcome:
    segment_id: str
    cls: str
    ok: bool
    detail: str
    expected_device: str = ""
    expected_time: float | None = None
    matched_ticket: str | None = None
    observed_time: float | None = None
    tickets: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BlindReport:
    root: str
    n_each: int
    outcomes: list[SegmentOutcome] = field(default_factory=list)
    isolation_ok: bool = False
    isolation_detail: str = ""
    gates: GateReport | None = None
    generated: bool = True

    @property
    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for o in self.outcomes:
            counts[o.cls] = counts.get(o.cls, 0) + (1 if o.ok else 0)
        totals: dict[str, int] = {}
        for o in self.outcomes:
            totals[o.cls] = totals.get(o.cls, 0) + 1
        return {f"{k}_passed": counts.get(k, 0) for k in totals} | {f"{k}_total": v for k, v in totals.items()}

    @property
    def passed(self) -> bool:
        return (
            len(self.outcomes) == 3 * self.n_each
            and all(o.ok for o in self.outcomes)
            and self.isolation_ok
            and self.gates is not None
            and self.gates.passed
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "n_each": self.n_each,
            "generated": self.generated,
            "counts": self.counts,
            "isolation_ok": self.isolation_ok,
            "isolation_detail": self.isolation_detail,
            "gates": self.gates.to_dict() if self.gates else None,
            "passed": self.passed,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }

    def to_text(self) -> str:
        lines = ["=" * 72, "录音棚检修单系统 · 盲测报告", "=" * 72]
        for cls in ("present_silence", "unplug", "late_track"):
            items = [o for o in self.outcomes if o.cls == cls]
            ok = sum(1 for o in items if o.ok)
            zh = {"present_silence": "在场静默", "unplug": "拔线失联", "late_track": "迟到补轨"}[cls]
            lines.append(f"  {zh:<6} {ok:2d}/{len(items):2d} 通过")
            for o in items:
                if not o.ok:
                    lines.append(f"    [FAIL] {o.segment_id}: {o.detail}")
        lines.append(f"  多棚隔离: {'PASS' if self.isolation_ok else 'FAIL'} ({self.isolation_detail})")
        if self.gates:
            g = self.gates
            lines.append(
                f"  定位延迟: max={g.latency_max_ms:.2f}ms p95={g.latency_p95_ms:.2f}ms "
                f"(预算 {g.latency_budget_ms:.0f}ms) -> {'PASS' if g.latency_ok else 'FAIL'}"
            )
            lines.append(
                f"  20分钟常驻增量: {g.memory_delta_mib:.1f} MiB / {g.memory_blocks} 块 "
                f"(预算 {g.memory_budget_mib:.0f}MiB) -> {'PASS' if g.memory_ok else 'FAIL'}"
            )
        lines.append("-" * 72)
        lines.append("总体结论: " + ("PASS — 全部盲测与门禁通过" if self.passed else "FAIL — 存在未通过项"))
        return "\n".join(lines)


def _rss_mib() -> float:
    try:
        for line in open("/proc/self/status", "r", encoding="utf-8"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0  # kB -> MiB
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux ru_maxrss in kB


def latency_benchmark(
    ticks: int = 240,
    n_channels: int = 8,
    block_s: float = 0.02,
    event_tick: int = 50,
    event_channel: int = 2,
) -> dict[str, float]:
    """Time the full per-tick path: PCM energy -> state machine -> panel localization."""
    sr = 48000
    block_frames = int(round(block_s * sr))
    # Build one deterministic voice block per channel and a dead block.
    voice_blocks: list[bytes] = []
    for ch in range(n_channels):
        import array
        import math

        arr = array.array("h")
        f0 = 160.0 + 38.0 * ch
        for i in range(block_frames):
            t = i / sr
            env = 0.5 + 0.5 * math.sin(math.pi * i / block_frames)
            v = 0.3 * env * (0.7 * math.sin(2 * math.pi * f0 * t) + 0.3 * math.sin(2 * math.pi * f0 * 1.5 * t))
            arr.append(int(max(-1, min(1, v)) * 32767))
        voice_blocks.append(arr.tobytes())
    dead_block = b"\x00\x00" * block_frames

    system_rt = _LatencyRuntime(n_channels)
    latencies_ms: list[float] = []
    detect_to_panel: list[float] = []
    for tick in range(ticks):
        t = tick * block_s
        t0 = time.perf_counter()
        for ch in range(n_channels):
            dead_now = ch == event_channel and tick >= event_tick
            data = dead_block if dead_now else voice_blocks[ch]
            rms, peak = wavio.rms_peak(data, 2)
            mon = system_rt.monitors[ch]
            for kind, ep in mon.push(t, rms, peak):
                if kind == "confirmed":
                    src = AudioSource(path="", studio_id="LAT", device_id=f"mic-{ch + 1}",
                                      channel=ch, multichannel=False, nchannels=1)
                    before = time.perf_counter()
                    system_rt.runtime._on_confirmed(ep, src, ch)
                    detect_to_panel.append((time.perf_counter() - before) * 1000.0)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    latencies_sorted = sorted(latencies_ms)
    p95 = latencies_sorted[min(len(latencies_sorted) - 1, int(0.95 * len(latencies_sorted)))]
    return {
        "max_tick_ms": max(latencies_ms),
        "p95_tick_ms": p95,
        "max_detect_to_panel_ms": max(detect_to_panel, default=0.0),
        "ticks": ticks,
        "panel_max_latency_ms": max(system_rt.runtime.panel.localization_latencies_ms, default=0.0),
    }


class _LatencyRuntime:
    """Minimal runtime-like holder for the latency harness."""

    def __init__(self, n_channels: int):
        from .system import StudioRuntime

        self.runtime = StudioRuntime("LAT", machine_id="panel-latency")
        for ch in range(n_channels):
            self.runtime.panel.ensure_device(f"mic-{ch + 1}", ch)
        self.monitors = [TrackMonitor(f"mic-{ch + 1}", ch, block_s=0.02) for ch in range(n_channels)]


def memory_stress(minutes: float = 20.0, block_s: float = 0.02, n_channels: int = 8) -> dict[str, Any]:
    """Stream the equivalent of ``minutes`` of 8-channel audio with bounded state."""
    gc.collect()
    baseline = _rss_mib()
    total_blocks = int(round(minutes * 60.0 / block_s))
    holder = _LatencyRuntime(n_channels)
    voice_rms = 0.18
    for tick in range(total_blocks):
        t = tick * block_s
        for ch in range(n_channels):
            dead_now = ch == 2 and tick >= 200
            rms = 0.0 if dead_now else voice_rms
            holder.monitors[ch].push(t, rms, 0.2)
        if tick % 5000 == 0:
            # Simulate the periodic panel snapshot / ledger growth the real
            # product does; bounded structures must not grow with time.
            _ = holder.runtime.panel.snapshot()
    gc.collect()
    after = _rss_mib()
    return {
        "baseline_rss_mib": round(baseline, 2),
        "final_rss_mib": round(after, 2),
        "delta_mib": round(after - baseline, 2),
        "blocks": total_blocks * n_channels,
    }


def run_gates() -> GateReport:
    lat = latency_benchmark()
    mem = memory_stress()
    return GateReport(
        latency_max_ms=max(lat["max_tick_ms"], lat["max_detect_to_panel_ms"], lat["panel_max_latency_ms"]),
        latency_p95_ms=lat["p95_tick_ms"],
        latency_ticks=lat["ticks"],
        memory_delta_mib=mem["delta_mib"],
        memory_blocks=mem["blocks"],
        latency_budget_ms=LATENCY_BUDGET_MS,
        memory_budget_mib=MEMORY_GROWTH_BUDGET_MIB,
    )


# ---------------------------------------------------------------------------
# Blind evaluation
# ---------------------------------------------------------------------------

def _evaluate_segment(spec_dict: dict[str, Any]) -> SegmentOutcome:
    cls = spec_dict["cls"]
    seg_dir = spec_dict["dir"]
    truth = spec_dict.get("truth", {})
    expected_device = spec_dict["device_id"]
    expected_channel = spec_dict["channel"]
    expected_time = spec_dict.get("loss_time")

    if cls == "late_track":
        return _evaluate_late(spec_dict)

    system = StudioSystem()
    rt = system.load_case(seg_dir)
    rt.scan()
    DutyOfficer(rt.book, officer="盲测值班员").auto_adjudicate_all()

    tickets = [t.to_dict() for t in rt.book.tickets.values()]
    device_tickets = [t for t in rt.book.tickets.values() if t.device_id == expected_device]

    if cls == "unplug":
        dispatched = [
            t for t in device_tickets
            if t.status == TicketStatus.DISPATCHED.value and t.channel == expected_channel
        ]
        best = None
        for t in dispatched:
            if t.lost_at is None or expected_time is None:
                continue
            err = abs(t.lost_at - expected_time)
            if best is None or err < best[0]:
                best = (err, t)
        if best is None:
            return SegmentOutcome(
                spec_dict["segment_id"], cls, False,
                f"未找到设备 {expected_device} ch{expected_channel} 的已派修工单",
                expected_device, expected_time, tickets=tickets,
            )
        err, ticket = best
        ok = err <= TIME_TOL_S
        return SegmentOutcome(
            spec_dict["segment_id"], cls, ok,
            f"工单 {ticket.ticket_id} 对应 {expected_device}，失联时刻 "
            f"{ticket.lost_at:.3f}s vs 真值 {expected_time:.3f}s，误差 {err * 1000:.0f}ms",
            expected_device, expected_time, ticket.ticket_id, ticket.lost_at, tickets,
        )

    # present_silence: the candidate must be cancelled and never dispatched.
    cancelled = [
        t for t in device_tickets
        if t.status == TicketStatus.CANCELLED.value and t.suggested_class == "actor_silence"
    ]
    dispatched = [t for t in device_tickets if t.status == TicketStatus.DISPATCHED.value]
    if dispatched:
        return SegmentOutcome(
            spec_dict["segment_id"], cls, False,
            f"在场静默段被错误派修: {[t.ticket_id for t in dispatched]}",
            expected_device, expected_time, tickets=tickets,
        )
    if not cancelled:
        return SegmentOutcome(
            spec_dict["segment_id"], cls, False,
            f"未产生并撤单的演员静默工单（设备 {expected_device}）",
            expected_device, expected_time, tickets=tickets,
        )
    t = cancelled[0]
    return SegmentOutcome(
        spec_dict["segment_id"], cls, True,
        f"静默候选单 {t.ticket_id} 经试听判定演员静默并撤单",
        expected_device, expected_time, t.ticket_id, t.lost_at, tickets,
    )


def _evaluate_late(spec_dict: dict[str, Any]) -> SegmentOutcome:
    initial_dir = spec_dict["initial_dir"]
    final_wav = spec_dict["target_wav"]
    expected_device = spec_dict["device_id"]
    tickets_before: list[dict[str, Any]] = []
    system = StudioSystem()
    rt = system.load_case(initial_dir)
    report = rt.scan()
    before = [t for t in rt.book.tickets.values() if t.device_id == expected_device]
    if not before or all(t.status not in (TicketStatus.OPEN.value, TicketStatus.REVIEWING.value) for t in before):
        return SegmentOutcome(
            spec_dict["segment_id"], "late_track", False,
            f"开场未对迟到轨道 {expected_device} 开出本机误报单",
            expected_device, spec_dict.get("loss_time"),
            [t.to_dict() for t in rt.book.tickets.values()],
        )
    initial_ticket_id = before[0].ticket_id
    tickets_before = [t.to_dict() for t in rt.book.tickets.values()]

    ingest = rt.ingest_recording(expected_device, final_wav)
    after = [t for t in rt.book.tickets.values() if t.device_id == expected_device]
    cleared = [t for t in after if t.status in (TicketStatus.CLEARED.value, TicketStatus.CANCELLED.value)]
    dispatched = [t for t in after if t.status == TicketStatus.DISPATCHED.value]
    if dispatched:
        return SegmentOutcome(
            spec_dict["segment_id"], "late_track", False,
            f"迟回正常录音后仍被派修: {[t.ticket_id for t in dispatched]}",
            expected_device, spec_dict.get("loss_time"),
            [t.to_dict() for t in rt.book.tickets.values()],
        )
    if not cleared:
        return SegmentOutcome(
            spec_dict["segment_id"], "late_track", False,
            f"迟回录音未解除误报（cleared={ingest['cleared_tickets']}，状态="
            f"{[t.status for t in after]}）",
            expected_device, spec_dict.get("loss_time"),
            [t.to_dict() for t in rt.book.tickets.values()],
        )
    ct = cleared[0]
    return SegmentOutcome(
        spec_dict["segment_id"], "late_track", True,
        f"开场误报单 {initial_ticket_id} 被迟回正常录音解除（{ct.status}，{ct.cleared_reason}）",
        expected_device, spec_dict.get("loss_time"), ct.ticket_id, ct.lost_at,
        [t.to_dict() for t in rt.book.tickets.values()],
    )


def evaluate_isolation(root: str) -> tuple[bool, str]:
    multi = os.path.join(root, "multi")
    if not os.path.isdir(multi):
        return False, "缺少 multi 多棚夹具"
    system = StudioSystem()
    system.load_root(multi)
    system.scan_all()
    if "A" not in system.studios or "B" not in system.studios:
        return False, f"多棚加载失败: {list(system.studios)}"
    snap_a_before = system.ledger_snapshot("A")
    closed = system.close_other_studios_tracks("A")
    snap_a_after = system.ledger_snapshot("A")
    if snap_a_before != snap_a_after:
        return False, "关闭其他棚轨道后 A 棚工单台账发生变化"
    a_tickets = system.studios["A"].book.tickets.values()
    a_unplug = [t for t in a_tickets if t.kind == "mic_disconnect"]
    if not a_unplug:
        return False, "A 棚未检出拔线工单"
    b_closed = all(
        system.studios["B"].panel.devices[d].state == "closed"
        for d in closed.get("B", [])
    )
    if not b_closed:
        return False, "B 棚轨道未被关闭"
    # Closing A's own tracks must not touch B's ledger either (symmetry).
    snap_b_before = system.ledger_snapshot("B")
    system.close_tracks("A")
    snap_b_after = system.ledger_snapshot("B")
    if snap_b_before != snap_b_after:
        return False, "关闭 A 棚轨道后 B 棚工单台账发生变化"
    return True, f"A/B 台账隔离；已关闭其他棚轨道 {closed}"


def run_blind_evaluation(
    root: str | None = None,
    n_each: int = BLIND_EACH,
    duration_s: float = 3.0,
    seed: int = 20261208,
    regenerate: bool = False,
    run_gates_flag: bool = True,
) -> BlindReport:
    if root is None:
        root = tempfile.mkdtemp(prefix="voicebatch-studio-blind-")
    index_path = os.path.join(root, "blind_index.json")
    generated = not (os.path.exists(index_path) and not regenerate)
    if generated:
        generate_blind_case(root, n_each=n_each, duration_s=duration_s, seed=seed)
    with open(index_path, "r", encoding="utf-8") as fh:
        index = json_load(fh)
    specs = index["segments"]

    report = BlindReport(root=root, n_each=n_each, generated=generated)
    for spec in specs:
        try:
            report.outcomes.append(_evaluate_segment(spec))
        except Exception as exc:  # keep evaluating all segments
            report.outcomes.append(
                SegmentOutcome(spec.get("segment_id", "?"), spec.get("cls", "?"), False, f"异常: {type(exc).__name__}: {exc}")
            )
    try:
        report.isolation_ok, report.isolation_detail = evaluate_isolation(root)
    except Exception as exc:
        report.isolation_ok = False
        report.isolation_detail = f"隔离检查异常: {type(exc).__name__}: {exc}"
    if run_gates_flag:
        report.gates = run_gates()
    return report


def json_load(fh: Any) -> Any:
    import json

    return json.load(fh)
