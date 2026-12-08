"""Recording-studio maintenance ticket system.

Drives 检修单 (maintenance tickets) from per-track 48 kHz recordings together
with device presence records.  A duty officer can audition the segment around
an anomaly, distinguish actor present-silence from microphone disconnect, and
dispatch a repair or cancel the ticket.  Studio runtimes are hard-isolated, a
late returning normal recording clears the local false alarm, and the
detection-to-panel localization path meets the 350 ms / 80 MiB gates.

Public API
----------
Core types and constants:
    SAMPLE_RATE, N_CHANNELS, BLOCK_S, LATENCY_BUDGET_MS, MEMORY_GROWTH_BUDGET_MIB
    ScenarioClass, TicketStatus, TicketKind, OfficerDecision
    PresenceEvent, LossEvent, Ticket, Audition, GateReport

Pipeline:
    wavio (streaming WAV/PCM helpers)
    PresenceLog / load_presence_file / parse_time
    TrackMonitor / Episode / classify_episode
    Panel / DevicePanelState
    TicketBook
    Reviewer / DutyOfficer
    AudioSource / discover_sources / infer_track_index
    StudioRuntime / StudioSystem
    generate_blind_case / SegmentSpec
    run_blind_evaluation / run_gates / latency_benchmark / memory_stress
    serve
    cli.main
"""

from __future__ import annotations

from . import blindcorpus, evaluate, panel, presence, reviewer, system, tickets, types, wavio
from .blindcorpus import SegmentSpec, generate_blind_case
from .detector import Episode, TrackMonitor, classify_episode
from .evaluate import (
    BlindReport,
    SegmentOutcome,
    latency_benchmark,
    memory_stress,
    run_blind_evaluation,
    run_gates,
)
from .panel import DevicePanelState, Panel
from .presence import PresenceLog, PresenceEvent as PresenceRecord, load_presence_file, parse_time
from .reviewer import DutyOfficer, Reviewer
from .server import serve
from .system import AudioSource, StudioRuntime, StudioSystem, discover_sources, infer_track_index
from .tickets import TicketBook
from .types import (
    BLOCK_S,
    LATENCY_BUDGET_MS,
    MEMORY_GROWTH_BUDGET_MIB,
    N_CHANNELS,
    SAMPLE_RATE,
    Audition,
    GateReport,
    LossEvent,
    OfficerDecision,
    ScenarioClass,
    Ticket,
    TicketKind,
    TicketStatus,
    PresenceEvent,
)
from .wavio import (
    extract_window,
    iter_block_sets,
    iter_mono_blocks,
    refine_dead_onset,
    rms_peak,
    read_window_pcm,
    wav_info,
    write_wav,
)

__all__ = [
    # constants
    "SAMPLE_RATE",
    "N_CHANNELS",
    "BLOCK_S",
    "LATENCY_BUDGET_MS",
    "MEMORY_GROWTH_BUDGET_MIB",
    # enums / types
    "ScenarioClass",
    "TicketStatus",
    "TicketKind",
    "OfficerDecision",
    "PresenceEvent",
    "PresenceRecord",
    "LossEvent",
    "Ticket",
    "Audition",
    "GateReport",
    "SegmentSpec",
    "SegmentOutcome",
    "BlindReport",
    "AudioSource",
    "Episode",
    "DevicePanelState",
    # modules
    "types",
    "wavio",
    "presence",
    "detector",
    "panel",
    "tickets",
    "reviewer",
    "system",
    "blindcorpus",
    "evaluate",
    "server",
    "cli",
    # presence / audio helpers
    "PresenceLog",
    "load_presence_file",
    "parse_time",
    "wav_info",
    "rms_peak",
    "iter_block_sets",
    "iter_mono_blocks",
    "read_window_pcm",
    "extract_window",
    "refine_dead_onset",
    "write_wav",
    # detection / panel / books / workflow
    "TrackMonitor",
    "classify_episode",
    "Panel",
    "TicketBook",
    "Reviewer",
    "DutyOfficer",
    "discover_sources",
    "infer_track_index",
    "StudioRuntime",
    "StudioSystem",
    # corpus / evaluation / gates / server
    "generate_blind_case",
    "run_blind_evaluation",
    "run_gates",
    "latency_benchmark",
    "memory_stress",
    "serve",
]


def __getattr__(name: str):
    # Lazy so ``python -m voicebatch.studio.cli`` is not pre-imported by the
    # package facade (avoids a runpy "found in sys.modules" warning).
    if name == "cli":
        import importlib

        return importlib.import_module(".cli", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
