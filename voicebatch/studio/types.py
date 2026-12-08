"""Core domain types for the recording-studio maintenance ticket system.

The system fuses two kinds of evidence for every studio's eight tracks:

* the track recordings themselves (48 kHz PCM WAV files, one per track or
  one interleaved eight-channel file);
* device presence records (who/which microphone was present/connected and
  when).

Detection turns a sustained dead/low-energy episode into a localization event
on the studio panel and opens a maintenance ticket.  The duty officer then
auditions the segment around the anomaly and either dispatches a repair or
cancels the ticket; a late normal recording automatically clears a local
false alarm.
"""

from __future__ import annotations

import enum
import time
from dataclasses import asdict, dataclass, field
from typing import Any

SAMPLE_RATE = 48000
N_CHANNELS = 8
BLOCK_S = 0.02  # 20 ms analysis blocks -> 20 ms nominal time resolution

# Acceptance gates from the task specification.
LATENCY_BUDGET_MS = 350.0
MEMORY_GROWTH_BUDGET_MIB = 80.0
BLIND_EACH = 12  # present-silence / unplug / late-track segments each


class ScenarioClass(str, enum.Enum):
    """The three blind-test segment families."""

    PRESENT_SILENCE = "present_silence"  # 在场静默：演员在场但没有发声
    UNPLUG = "unplug"                    # 拔线：话筒失联
    LATE_TRACK = "late_track"            # 迟到补轨：正常录音迟回


class TicketStatus(str, enum.Enum):
    OPEN = "open"            # 自动开单，等待值班员处理
    REVIEWING = "reviewing"  # 值班员正在试听
    DISPATCHED = "dispatched"  # 已派修
    CANCELLED = "cancelled"  # 撤单（演员静默等误报）
    CLEARED = "cleared"      # 迟回的正常录音自动解除本机误报


class TicketKind(str, enum.Enum):
    MIC_LOSS = "mic_disconnect"        # 录音持续死寂 + 在场记录离线
    ACTOR_SILENCE = "actor_silence"    # 低能量间隙但设备在场、前后有语音
    TRACK_MISSING = "track_missing"    # 轨道录音缺失/尚未迟到


class OfficerDecision(str, enum.Enum):
    DISPATCH = "dispatch"
    CANCEL = "cancel"


# Human-readable Chinese labels kept alongside the stable English tokens so
# both machine checks and the Chinese panel/CLI render naturally.
STATUS_ZH = {
    TicketStatus.OPEN.value: "待处理",
    TicketStatus.REVIEWING.value: "试听中",
    TicketStatus.DISPATCHED.value: "已派修",
    TicketStatus.CANCELLED.value: "已撤单",
    TicketStatus.CLEARED.value: "已解除误报",
}

KIND_ZH = {
    TicketKind.MIC_LOSS.value: "话筒失联",
    TicketKind.ACTOR_SILENCE.value: "演员静默",
    TicketKind.TRACK_MISSING.value: "迟到缺轨",
}


def now_wall() -> float:
    return time.time()


@dataclass
class PresenceEvent:
    """One device-presence observation on the session timeline."""

    studio_id: str
    device_id: str
    t: float
    present: bool
    source: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PresenceEvent":
        return cls(
            studio_id=str(d["studio_id"]),
            device_id=str(d["device_id"]),
            t=float(d["t"]),
            present=bool(d["present"]),
            source=str(d.get("source", "")),
            raw=dict(d.get("raw", {})),
        )


@dataclass
class LossEvent:
    """A detected loss episode handed to the panel for localization."""

    key: str
    studio_id: str
    machine_id: str
    device_id: str
    channel: int | None
    onset: float                 # estimated actual loss time on the timeline (s)
    coarse_onset: float
    onset_refined: bool
    kind: str
    suggested_class: str | None
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    detected_perf: float = 0.0  # perf_counter at confirmation (discovery)
    localized_perf: float = 0.0  # perf_counter when the panel located it

    @property
    def latency_ms(self) -> float:
        if not self.detected_perf or not self.localized_perf:
            return 0.0
        return (self.localized_perf - self.detected_perf) * 1000.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["latency_ms"] = round(self.latency_ms, 4)
        return d


@dataclass
class Ticket:
    """A maintenance ticket (检修单) scoped to one studio machine."""

    ticket_id: str
    studio_id: str
    machine_id: str
    device_id: str
    channel: int | None
    kind: str
    status: str = TicketStatus.OPEN.value
    created_at: float = field(default_factory=now_wall)
    seq: int = 0
    lost_at: float | None = None
    onset_tolerance_s: float = 0.05
    suggested_class: str | None = None
    confidence: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)
    source_files: list[str] = field(default_factory=list)
    audition_path: str | None = None
    review: dict[str, Any] = field(default_factory=dict)
    decision: dict[str, Any] | None = None
    cleared_reason: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    updated_at: float = field(default_factory=now_wall)

    def add_history(self, action: str, detail: str = "", **extra: Any) -> None:
        entry: dict[str, Any] = {
            "at": now_wall(),
            "action": action,
            "detail": detail,
        }
        entry.update(extra)
        self.history.append(entry)
        self.updated_at = entry["at"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Ticket":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in d.items() if k in known}
        return cls(**kwargs)

    @property
    def status_zh(self) -> str:
        return STATUS_ZH.get(self.status, self.status)

    @property
    def kind_zh(self) -> str:
        return KIND_ZH.get(self.kind, self.kind)


@dataclass
class Audition:
    """Result of cutting the before/after segment around an anomaly."""

    ticket_id: str
    path: str
    studio_id: str
    device_id: str
    channel: int | None
    start_s: float
    end_s: float
    duration_s: float
    before_rms: float | None = None
    after_rms: float | None = None
    gap_rms: float | None = None
    verdict_hint: str | None = None
    verdict_reason: str = ""
    context_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GateReport:
    latency_max_ms: float
    latency_p95_ms: float
    latency_ticks: int
    memory_delta_mib: float
    memory_blocks: int
    latency_budget_ms: float = LATENCY_BUDGET_MS
    memory_budget_mib: float = MEMORY_GROWTH_BUDGET_MIB

    @property
    def latency_ok(self) -> bool:
        return self.latency_max_ms <= self.latency_budget_ms

    @property
    def memory_ok(self) -> bool:
        return self.memory_delta_mib <= self.memory_budget_mib

    @property
    def passed(self) -> bool:
        return self.latency_ok and self.memory_ok

    def to_dict(self) -> dict[str, Any]:
        return {
            "latency_max_ms": round(self.latency_max_ms, 3),
            "latency_p95_ms": round(self.latency_p95_ms, 3),
            "latency_ticks": self.latency_ticks,
            "latency_budget_ms": self.latency_budget_ms,
            "latency_ok": self.latency_ok,
            "memory_delta_mib": round(self.memory_delta_mib, 2),
            "memory_blocks": self.memory_blocks,
            "memory_budget_mib": self.memory_budget_mib,
            "memory_ok": self.memory_ok,
            "passed": self.passed,
        }
