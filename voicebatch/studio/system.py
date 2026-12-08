"""Multi-studio orchestration and the stateful scan/reconcile lifecycle.

* :class:`StudioRuntime` owns one studio's tracks, presence log, ticket book
  and panel.  All ticket mutations stay inside that runtime.
* :class:`StudioSystem` routes case directories to runtimes by studio id and
  provides the isolation guarantee: closing another studio's tracks never
  touches this studio's ticket ledger.
* Re-scanning a case directory (or explicitly ingesting a late recording)
  reconciles open false alarms: a late normal recording covering the suspected
  loss interval automatically clears the local ticket.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from . import wavio
from .detector import Episode, TrackMonitor, classify_episode
from .panel import Panel
from .presence import PresenceLog, load_presence_file
from .tickets import TicketBook
from .types import (
    LossEvent,
    TicketKind,
    TicketStatus,
    now_wall,
)

WAV_SUFFIXES = (".wav", ".wave")
STUDIO_PATH_RE = re.compile(r"studio[_\-]?([A-Za-z0-9]+)", re.IGNORECASE)
BOOTH_PATH_RE = re.compile(r"棚[_\-]?([A-Za-z0-9]+)")
TRACK_NUM_RE = re.compile(r"(?:track|mic|microphone|ch|channel|device|轨|话筒|麦克风|设备)[_\-\s]*0*(\d+)", re.IGNORECASE)


@dataclass
class AudioSource:
    path: str
    studio_id: str
    device_id: str
    channel: int | None          # 0-based channel when this source maps to one
    multichannel: bool
    nchannels: int
    device_map: list[str] = field(default_factory=list)  # channel -> device_id for bundles
    mtime_ns: int = 0
    size: int = 0

    def signature(self) -> tuple[int, int]:
        return (self.mtime_ns, self.size)


def _stat(path: str) -> tuple[int, int]:
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


def infer_track_index(stem: str) -> int | None:
    m = TRACK_NUM_RE.search(stem)
    if not m:
        return None
    return int(m.group(1))


def _studio_hint_from_path(path: str, known: set[str]) -> str | None:
    parts = path.split(os.sep)
    for part in parts:
        m = STUDIO_PATH_RE.search(part) or BOOTH_PATH_RE.search(part)
        if m:
            return m.group(1).upper()
    for part in parts:
        if part in known:
            return part
    return None


def _load_manifests(root: str) -> list[dict[str, Any]]:
    manifests: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".git", "audition", "clips")]
        for name in filenames:
            low = name.lower()
            if not low.endswith(".json"):
                continue
            if name in ("truth.json", "blind_index.json") or "truth" in low:
                continue  # scoring labels are never used by detection
            if name.lower() in ("manifest.json", "case.json", "devices.json", "setup.json") or "manifest" in low:
                try:
                    with open(os.path.join(dirpath, name), "r", encoding="utf-8-sig") as fh:
                        obj = json.load(fh)
                    if isinstance(obj, dict):
                        manifests.append(obj)
                except (json.JSONDecodeError, OSError):
                    continue
    return manifests


def _expected_devices(manifests: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return device_id -> {channel, file, studio_id} expectations."""
    expected: dict[str, dict[str, Any]] = {}
    for man in manifests:
        studio = man.get("studio_id") or man.get("studio")
        entries = man.get("expected_devices") or man.get("devices") or man.get("tracks")
        if isinstance(entries, dict):
            entries = [{"device_id": k, **(v if isinstance(v, dict) else {})} for k, v in entries.items()]
        if not isinstance(entries, list):
            continue
        for i, e in enumerate(entries):
            if not isinstance(e, dict):
                continue
            dev = e.get("device_id") or e.get("id") or e.get("name") or e.get("track_id")
            if dev is None:
                continue
            ch = e.get("channel", e.get("ch", e.get("index")))
            try:
                ch = int(ch) if ch is not None else i
            except (TypeError, ValueError):
                ch = i
            expected[str(dev)] = {
                "channel": ch,
                "file": e.get("file") or e.get("path") or e.get("wav"),
                "studio_id": str(studio) if studio else None,
            }
    return expected


def discover_sources(case_dir: str, studio_id: str | None = None) -> tuple[list[AudioSource], PresenceLog, dict[str, dict[str, Any]]]:
    """Discover audio sources, presence records and device expectations."""
    case_dir = os.path.abspath(case_dir)
    wavs: list[str] = []
    for dirpath, dirnames, filenames in os.walk(case_dir):
        dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".git", "audition", "clips")]
        for name in filenames:
            if name.lower().endswith(WAV_SUFFIXES):
                wavs.append(os.path.join(dirpath, name))
    wavs = sorted(wavs)

    presence = PresenceLog.load(case_dir)
    manifests = _load_manifests(case_dir)
    expected = _expected_devices(manifests)

    if studio_id is None:
        for man in manifests:
            sid = man.get("studio_id") or man.get("studio")
            if sid:
                studio_id = str(sid)
                break
    if studio_id is None and presence.events:
        sids = {e.studio_id for e in presence.events}
        if len(sids) == 1:
            studio_id = next(iter(sids))
    if studio_id is None:
        known = {e.studio_id for e in presence.events}
        for p in wavs:
            hint = _studio_hint_from_path(p, known)
            if hint:
                studio_id = hint
                break
    if studio_id is None:
        studio_id = os.path.basename(case_dir.rstrip(os.sep)) or "studio"

    # Build canonical device ids from expectations keyed by channel/file.
    sources: list[AudioSource] = []
    used_device_channels: set[tuple[str, int]] = set()
    mono_index_assign: list[AudioSource] = []

    for path in wavs:
        info = wavio.wav_info(path)
        mtime, size = _stat(path)
        rel = os.path.relpath(path, case_dir)
        if info.channels > 1:
            dev_map: list[str] = []
            # Manifest channel mapping if it references this file.
            for ch in range(info.channels):
                dev_id = None
                for edev, einfo in expected.items():
                    ef = einfo.get("file")
                    if ef and os.path.normpath(os.path.join(case_dir, ef)) == os.path.normpath(path) and einfo["channel"] == ch:
                        dev_id = edev
                        break
                if dev_id is None:
                    dev_id = f"{os.path.splitext(os.path.basename(path))[0]}_ch{ch + 1}"
                dev_map.append(dev_id)
            sources.append(
                AudioSource(
                    path=path, studio_id=studio_id, device_id=os.path.basename(path),
                    channel=None, multichannel=True, nchannels=info.channels,
                    device_map=dev_map, mtime_ns=mtime, size=size,
                )
            )
        else:
            stem = os.path.splitext(os.path.basename(path))[0]
            idx = infer_track_index(stem)
            channel: int | None = None
            device_id = stem
            # Match an expected device by referenced file or parsed index.
            for edev, einfo in expected.items():
                ef = einfo.get("file")
                if ef:
                    candidate = os.path.normpath(os.path.join(case_dir, ef))
                    if candidate == os.path.normpath(path):
                        device_id = edev
                        channel = einfo["channel"]
                        break
            if channel is None and idx is not None:
                # Numbers 1..8 with no zero suggest 1-based labeling.
                channel = idx - 1 if 1 <= idx <= 8 and not _has_zero_number(wavs) else idx
                if channel < 0:
                    channel = idx
                # Prefer the manifest device id for this channel if available.
                for edev, einfo in expected.items():
                    if einfo["channel"] == channel and not einfo.get("file"):
                        device_id = edev
                        break
            src = AudioSource(
                path=path, studio_id=studio_id, device_id=device_id,
                channel=channel, multichannel=False, nchannels=1,
                mtime_ns=mtime, size=size,
            )
            sources.append(src)
            mono_index_assign.append(src)
            if channel is not None:
                used_device_channels.add((studio_id, channel))

    # Assign sequential channels to mono tracks whose index could not be parsed.
    unassigned = [s for s in mono_index_assign if s.channel is None]
    assigned_channels = {s.channel for s in mono_index_assign if s.channel is not None}
    next_ch = 0
    for src in unassigned:
        while next_ch in assigned_channels:
            next_ch += 1
        src.channel = next_ch
        assigned_channels.add(next_ch)
        used_device_channels.add((studio_id, next_ch))
        next_ch += 1

    return sources, presence.for_studio(studio_id) if presence.events else PresenceLog(), expected


def _has_zero_number(wavs: list[str]) -> bool:
    for p in wavs:
        stem = os.path.splitext(os.path.basename(p))[0]
        m = TRACK_NUM_RE.search(stem)
        if m and m.group(1) == "0":
            return True
        if re.search(r"(?:^|[_-\s])0(?:[_-\s.]|$)", stem):
            return True
    return False


def _dir_looks_like_case(d: str) -> bool:
    """True when ``d`` is itself one studio case (metadata or own audio)."""
    try:
        names = os.listdir(d)
    except OSError:
        return False
    for name in names:
        low = name.lower()
        full = os.path.join(d, name)
        if os.path.isfile(full) and low.endswith(WAV_SUFFIXES):
            return True
        if os.path.isfile(full) and low in ("case.json", "manifest.json", "devices.json", "setup.json", "arrivals.json"):
            return True
        if os.path.isfile(full) and low.endswith(".jsonl"):
            return True
        if os.path.isfile(full) and "presence" in low:
            return True
    audio_dir = os.path.join(d, "audio")
    if os.path.isdir(audio_dir):
        try:
            if any(f.lower().endswith(WAV_SUFFIXES) for f in os.listdir(audio_dir)):
                return True
        except OSError:
            pass
    return False


def _studio_prefix(studio_id: str) -> str:
    """Ticket id prefix: keep ids readable for ids already shaped STUDIO-xx."""
    return studio_id if studio_id.upper().startswith("STUDIO-") else f"STUDIO-{studio_id}"


class StudioRuntime:
    """One studio's complete monitoring/ticket runtime (one local panel)."""

    def __init__(
        self,
        studio_id: str | None = None,
        case_dir: str | None = None,
        machine_id: str | None = None,
        block_s: float = 0.02,
        officer_name: str = "值班员",
    ):
        self.studio_id = studio_id or "studio"
        self.case_dir = os.path.abspath(case_dir) if case_dir else None
        self.machine_id = machine_id or f"panel-{self.studio_id}"
        self._machine_id_explicit = machine_id is not None
        self.block_s = block_s
        self.officer_name = officer_name
        self.book = TicketBook(self.studio_id, prefix=_studio_prefix(self.studio_id))
        self.panel = Panel(self.studio_id, self.machine_id)
        self.presence = PresenceLog()
        self.sources: list[AudioSource] = []
        self.expected: dict[str, dict[str, Any]] = {}
        self.loss_events: list[LossEvent] = []
        self.scan_reports: list[dict[str, Any]] = []
        self._monitors: dict[str, TrackMonitor] = {}
        self._device_source: dict[str, AudioSource] = {}

    # ------------------------------------------------------------------ load
    def load(self, case_dir: str | None = None) -> "StudioRuntime":
        if case_dir is not None:
            self.case_dir = os.path.abspath(case_dir)
        if not self.case_dir:
            raise ValueError("StudioRuntime needs a case directory")
        sources, presence, expected = discover_sources(self.case_dir, None)
        # Discovery can resolve a more specific studio id from the manifest or
        # presence records; adopt it before any ticket is created.
        resolved = sources and sources[0].studio_id or os.path.basename(self.case_dir.rstrip(os.sep))
        if presence.events:
            sids = {e.studio_id for e in presence.events}
            if len(sids) == 1:
                resolved = next(iter(sids))
        if resolved != self.studio_id and not self.book.tickets:
            self.studio_id = resolved
            if not self._machine_id_explicit:
                self.machine_id = f"panel-{resolved}"
            self.book = TicketBook(resolved, prefix=_studio_prefix(resolved))
            self.panel = Panel(resolved, self.machine_id)
        self.sources = sources
        self.presence = presence
        self.expected = expected
        self._rebuild_panel_devices()
        return self

    def _rebuild_panel_devices(self) -> None:
        device_ids: list[str] = []
        for src in self.sources:
            if src.multichannel:
                for dev in src.device_map:
                    if dev not in self.panel.devices:
                        ch = src.device_map.index(dev)
                        self.panel.ensure_device(dev, ch)
                    device_ids.append(dev)
            else:
                if src.device_id not in self.panel.devices:
                    self.panel.ensure_device(src.device_id, src.channel)
                device_ids.append(src.device_id)
        for dev, info in self.expected.items():
            if dev not in self.panel.devices:
                self.panel.ensure_device(dev, info.get("channel"))

    # ------------------------------------------------------------------ scan
    def scan(self) -> dict[str, Any]:
        """Analyze every current source, open tickets, localize on panel, reconcile."""
        if self.case_dir:
            self.load()
        if not self.sources:
            return {"studio_id": self.studio_id, "machine_id": self.machine_id,
                    "sources": 0, "tickets": self.book.summary(), "cleared_now": [],
                    "elapsed_ms": 0.0, "max_localization_latency_ms": 0.0}
        started = time.perf_counter()
        self._monitors = {}
        self._device_source = {}
        for src in self.sources:
            self._analyze_source(src)
        self._finalize_monitors()
        self._raise_missing_expected()
        cleared = self.reconcile_late()
        report = {
            "studio_id": self.studio_id,
            "machine_id": self.machine_id,
            "sources": len(self.sources),
            "tickets": self.book.summary(),
            "cleared_now": cleared,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            "max_localization_latency_ms": (
                max(self.panel.localization_latencies_ms) if self.panel.localization_latencies_ms else 0.0
            ),
        }
        self.scan_reports.append(report)
        return report

    def _monitor_for(self, device_id: str, channel: int | None) -> TrackMonitor:
        mon = self._monitors.get(device_id)
        if mon is None:
            mon = TrackMonitor(device_id, channel=channel, block_s=self.block_s)
            self._monitors[device_id] = mon
        return mon

    def _analyze_source(self, src: AudioSource) -> None:
        self._device_source[src.device_id] = src
        if src.multichannel:
            monitors = [
                self._monitor_for(dev, ch) for ch, dev in enumerate(src.device_map)
            ]
            # Each mapped channel device resolves to the same interleaved
            # source so _finalize_monitors can close its EOF episodes.
            for dev in src.device_map:
                self._device_source[dev] = src
            for bs in wavio.iter_block_sets(src.path, block_s=self.block_s):
                for ch, cb in enumerate(bs.channels):
                    if ch >= len(monitors):
                        break
                    self._feed(monitors[ch], cb.t, cb.rms, cb.peak, src, ch)
        else:
            mon = self._monitor_for(src.device_id, src.channel)
            for cb in wavio.iter_mono_blocks(src.path, block_s=self.block_s, channel=0):
                self._feed(mon, cb.t, cb.rms, cb.peak, src, src.channel)

    def _feed(self, mon: TrackMonitor, t: float, rms: float, peak: float, src: AudioSource, channel: int | None) -> None:
        for kind, ep in mon.push(t, rms, peak):
            if kind == "confirmed":
                self._on_confirmed(ep, src, channel)
            else:
                self._on_ended(ep, src, channel)

    def _on_confirmed(self, ep: Episode, src: AudioSource, channel: int | None) -> None:
        event = LossEvent(
            key=ep.key,
            studio_id=self.studio_id,
            machine_id=self.machine_id,
            device_id=ep.device_id,
            channel=channel if channel is not None else ep.channel,
            onset=ep.start_t,
            coarse_onset=ep.start_t,
            onset_refined=False,
            kind=TicketKind.MIC_LOSS.value,
            suggested_class=None,
            confidence=0.5,
            evidence={"source_path": src.path},
            source=src.path,
            detected_perf=ep.confirmed_perf or time.perf_counter(),
        )
        self.panel.apply_loss(event)
        self.loss_events.append(event)
        ticket, created = self.book.open_ticket(
            key=f"{self.studio_id}|{ep.key}",
            device_id=ep.device_id,
            machine_id=self.machine_id,
            kind=TicketKind.MIC_LOSS.value,
            channel=event.channel,
            lost_at=ep.start_t,
            suggested_class="mic_disconnect",
            confidence=0.5,
            evidence={
                "source_path": src.path,
                "coarse_onset": round(ep.start_t, 4),
                "block_s": self.block_s,
                **{k: v for k, v in ep.to_dict().items() if k in ("min_rms", "mean_rms", "prev_rms", "zero_blocks", "n_blocks")},
            },
            source_files=[src.path],
        )
        self.panel.link_ticket(ep.device_id, ticket.ticket_id, state="suspect")
        event.evidence["ticket_id"] = ticket.ticket_id

    def _on_ended(self, ep: Episode, src: AudioSource, channel: int | None) -> None:
        duration = wavio.wav_info(src.path).duration if os.path.exists(src.path) else None
        kind, suggested, conf, evidence = classify_episode(
            ep, self.presence, self.studio_id, ep.device_id, duration_s=duration
        )
        refined = ep.start_t
        refined_ok = False
        if suggested == "mic_disconnect":
            ch_for_refine = channel if channel is not None else ep.channel
            refined = wavio.refine_dead_onset(src.path, ep.start_t, ch_for_refine)
            refined_ok = abs(refined - ep.start_t) <= 0.2
        evidence["refined_onset"] = round(refined, 4)
        evidence["onset_refined"] = refined_ok
        ticket = self.book.get_by_key(f"{self.studio_id}|{ep.key}")
        if ticket is None:
            # Sub-confirmation gap that produced no confirmed ticket.
            ticket, _ = self.book.open_ticket(
                key=f"{self.studio_id}|{ep.key}",
                device_id=ep.device_id,
                machine_id=self.machine_id,
                kind=kind,
                channel=channel,
                lost_at=refined,
                suggested_class=suggested,
                confidence=conf,
                evidence={"source_path": src.path, **evidence},
                source_files=[src.path],
            )
            self.panel.ensure_device(ep.device_id, channel)
            self.panel.link_ticket(ep.device_id, ticket.ticket_id)
        ticket.kind = kind
        ticket.suggested_class = suggested
        ticket.confidence = conf
        ticket.lost_at = refined
        ticket.evidence.update(evidence)
        if src.path not in ticket.source_files:
            ticket.source_files.append(src.path)
        state = "lost" if suggested == "mic_disconnect" else "silent"
        self.panel.mark(ep.device_id, state, note=suggested, ticket_id=ticket.ticket_id)

    def _finalize_monitors(self) -> None:
        for dev, mon in self._monitors.items():
            src = self._device_source.get(dev)
            for _kind, ep in mon.finish():
                if src is not None:
                    self._on_ended(ep, src, ep.channel)

    def _raise_missing_expected(self) -> None:
        present_devices = {s.device_id for s in self.sources if not s.multichannel}
        for src in self.sources:
            if src.multichannel:
                present_devices.update(src.device_map)
        for dev, info in self.expected.items():
            if dev in present_devices:
                continue
            if info.get("studio_id") and info["studio_id"] != self.studio_id:
                continue
            key = f"{self.studio_id}|{dev}|missing"
            ticket, created = self.book.open_ticket(
                key=key,
                device_id=dev,
                machine_id=self.machine_id,
                kind=TicketKind.TRACK_MISSING.value,
                channel=info.get("channel"),
                lost_at=None,
                suggested_class="late_track",
                confidence=0.8,
                evidence={"reason": "expected_track_recording_absent", "expectation": info},
                source_files=[],
            )
            self.panel.ensure_device(dev, info.get("channel"))
            self.panel.mark(dev, "missing", note="轨道录音缺失/迟到", ticket_id=ticket.ticket_id)
            if created:
                ticket.add_history("detect_missing", "应到轨道无录音文件，先开本机疑似失联单")

    # ------------------------------------------------------- late reconciliation
    def ingest_recording(self, device_id: str, wav_path: str, arrived_at: float | None = None) -> dict[str, Any]:
        """Register and analyze a late-arriving normal recording for one device."""
        wav_path = os.path.abspath(wav_path)
        info = wavio.wav_info(wav_path)
        mtime, size = _stat(wav_path)
        channel = self.panel.devices[device_id].channel if device_id in self.panel.devices else None
        src = AudioSource(
            path=wav_path, studio_id=self.studio_id, device_id=device_id,
            channel=channel, multichannel=(info.channels > 1), nchannels=info.channels,
            device_map=[f"{device_id}_ch{c+1}" for c in range(info.channels)] if info.channels > 1 else [],
            mtime_ns=mtime, size=size,
        )
        # Replace any prior source for this device (the late file is the new truth).
        self.sources = [s for s in self.sources if s.device_id != device_id]
        self.sources.append(src)
        self._device_source[device_id] = src
        mon = TrackMonitor(device_id, channel=channel, block_s=self.block_s)
        self._monitors[device_id] = mon
        if src.multichannel:
            monitors = [TrackMonitor(dev, ch, self.block_s) for ch, dev in enumerate(src.device_map)]
            for bs in wavio.iter_block_sets(wav_path, block_s=self.block_s):
                for ch, cb in enumerate(bs.channels):
                    self._feed(monitors[ch], cb.t, cb.rms, cb.peak, src, ch)
            for m in monitors:
                for _k, ep in m.finish():
                    self._on_ended(ep, src, m.channel)
        else:
            for cb in wavio.iter_mono_blocks(wav_path, block_s=self.block_s):
                self._feed(mon, cb.t, cb.rms, cb.peak, src, channel)
            for _k, ep in mon.finish():
                self._on_ended(ep, src, channel)
        cleared = self.reconcile_late()
        return {"device_id": device_id, "path": wav_path, "cleared_tickets": cleared, "arrived_at": arrived_at}

    def device_is_healthy(self, device_id: str) -> bool:
        src = self._device_source.get(device_id) or next((s for s in self.sources if s.device_id == device_id), None)
        if src is None or not os.path.exists(src.path):
            return False
        max_rms = 0.0
        persistent_dead = 0
        blocks = 0
        for bs in wavio.iter_block_sets(src.path, block_s=self.block_s):
            channels = bs.channels if src.multichannel else bs.channels[:1]
            for cb in channels:
                blocks += 1
                max_rms = max(max_rms, cb.rms)
                if cb.rms <= 0.001:
                    persistent_dead += 1
        if blocks == 0:
            return False
        # Healthy normal recording contains audible material and is not all-dead.
        return max_rms > 0.01 and persistent_dead < 0.5 * blocks

    def reconcile_late(self) -> list[str]:
        """Clear open false alarms contradicted by now-available normal audio."""
        cleared: list[str] = []
        for ticket in list(self.book.tickets.values()):
            if ticket.status in (TicketStatus.DISPATCHED.value, TicketStatus.CANCELLED.value, TicketStatus.CLEARED.value):
                continue
            dev = ticket.device_id
            healthy = self.device_is_healthy(dev)
            if not healthy:
                continue
            if ticket.kind == TicketKind.TRACK_MISSING.value:
                self.book.clear_false_alarm(
                    ticket.ticket_id,
                    "late_recording_normal",
                    evidence={"reason": "迟到补轨到达，录音正常，解除本机误报", "cleared_at_wall": now_wall()},
                )
                self.panel.mark(dev, "ok", note="迟回正常录音，误报已解除", ticket_id=ticket.ticket_id)
                cleared.append(ticket.ticket_id)
                continue
            if ticket.kind == TicketKind.MIC_LOSS.value:
                onset = ticket.lost_at if ticket.lost_at is not None else ticket.evidence.get("coarse_onset")
                still_loss = self._device_has_loss_near(dev, onset)
                if not still_loss:
                    self.book.clear_false_alarm(
                        ticket.ticket_id,
                        "late_recording_normal",
                        evidence={
                            "reason": "迟回的正常录音覆盖疑似失联区间，解除本机误报",
                            "contradicted_onset": onset,
                            "cleared_at_wall": now_wall(),
                        },
                    )
                    self.panel.mark(dev, "ok", note="迟回正常录音，误报已解除", ticket_id=ticket.ticket_id)
                    cleared.append(ticket.ticket_id)
        return cleared

    def _device_has_loss_near(self, device_id: str, onset: float | None, tol: float = 0.2) -> bool:
        mon = self._monitors.get(device_id)
        if mon is None:
            return False
        for ep in mon.episodes:
            if ep.suggested_class == "mic_disconnect" and onset is not None and abs(ep.start_t - onset) <= tol:
                return True
            if ep.suggested_class == "mic_disconnect" and onset is None:
                return True
        # Finalized classification lives on tickets/evidence; also inspect episode evidence via classify result cache.
        return any(
            t.device_id == device_id
            and t.kind == TicketKind.MIC_LOSS.value
            and t.status == TicketStatus.OPEN.value
            and (onset is None or (t.lost_at is not None and abs(t.lost_at - onset) <= tol))
            for t in self.book.tickets.values()
        )

    # ------------------------------------------------------------------ actions
    def close_track(self, device_id: str) -> None:
        """Close one track in THIS studio's panel only."""
        self.panel.close_track(device_id)

    def audition(self, ticket_id: str, **kw: Any):
        from .reviewer import Reviewer

        return Reviewer(out_dir=os.path.join(self.case_dir or ".", "audition")).audition(self.book, ticket_id, **kw)

    def snapshot(self) -> dict[str, Any]:
        return {
            "studio_id": self.studio_id,
            "machine_id": self.machine_id,
            "case_dir": self.case_dir,
            "panel": self.panel.snapshot(),
            "book": self.book.to_dict(),
            "presence": self.presence.to_dict(),
            "sources": [
                {
                    "path": s.path,
                    "device_id": s.device_id,
                    "channel": s.channel,
                    "multichannel": s.multichannel,
                    "nchannels": s.nchannels,
                    "device_map": s.device_map,
                }
                for s in self.sources
            ],
            "loss_events": [e.to_dict() for e in self.loss_events],
            "scan_reports": self.scan_reports,
        }

    def to_state(self) -> dict[str, Any]:
        snap = self.snapshot()
        snap["_state_version"] = 1
        return snap

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "StudioRuntime":
        rt = cls(state["studio_id"], case_dir=state.get("case_dir"), machine_id=state.get("machine_id"))
        rt.book = TicketBook.from_dict(state["book"])
        # Rebuild panel state from serialized snapshot.
        psnap = state.get("panel", {})
        rt.panel = Panel(rt.studio_id, rt.machine_id)
        for d in psnap.get("devices", []):
            dev = rt.panel.ensure_device(d["device_id"], d.get("channel"), d.get("label", ""))
            for k, v in d.items():
                if hasattr(dev, k):
                    setattr(dev, k, v)
        rt.presence = PresenceLog.from_dict(state.get("presence", []))
        loss_fields = {f for f in LossEvent.__dataclass_fields__}  # type: ignore[attr-defined]
        rt.loss_events = [
            LossEvent(**{k: v for k, v in e.items() if k in loss_fields})
            for e in state.get("loss_events", []) if "key" in e
        ]
        for s in state.get("sources", []):
            rt.sources.append(
                AudioSource(
                    path=s["path"], studio_id=rt.studio_id, device_id=s["device_id"],
                    channel=s.get("channel"), multichannel=s.get("multichannel", False),
                    nchannels=s.get("nchannels", 1), device_map=s.get("device_map", []),
                )
            )
        return rt


class StudioSystem:
    """Routes cases to per-studio runtimes with hard isolation boundaries."""

    def __init__(self) -> None:
        self.studios: dict[str, StudioRuntime] = {}

    def add(self, runtime: StudioRuntime) -> StudioRuntime:
        self.studios[runtime.studio_id] = runtime
        return runtime

    def get(self, studio_id: str) -> StudioRuntime | None:
        return self.studios.get(studio_id)

    def load_case(self, path: str, studio_id: str | None = None, machine_id: str | None = None) -> StudioRuntime:
        """Load a single studio case directory."""
        rt = StudioRuntime(studio_id or os.path.basename(os.path.abspath(path)), case_dir=path, machine_id=machine_id)
        rt.load(path)
        self.add(rt)
        return rt

    def load_root(self, root: str) -> "StudioSystem":
        """Load a case directory or a root containing several studio cases.

        A directory that looks like one case (top-level WAVs, case/manifest/
        presence metadata, or an ``audio/`` folder with WAVs) is loaded as a
        single studio.  Otherwise each immediate child that looks like a case
        becomes its own studio; studio ids are resolved from manifests.
        """
        root = os.path.abspath(root)
        if not os.path.isdir(root):
            raise FileNotFoundError(root)
        if _dir_looks_like_case(root):
            self.load_case(root)
            return self
        case_children: list[str] = []
        for name in sorted(os.listdir(root)):
            child = os.path.join(root, name)
            if not os.path.isdir(child) or name.startswith("."):
                continue
            if _dir_looks_like_case(child):
                case_children.append(child)
        if case_children:
            for child in case_children:
                sid = os.path.basename(child)
                m = STUDIO_PATH_RE.search(sid) or BOOTH_PATH_RE.search(sid)
                if m:
                    sid = m.group(1).upper()
                self.load_case(child, studio_id=sid)
            return self
        # Unknown layout: fall back to a recursive single-case discovery.
        self.load_case(root)
        return self

    def scan_all(self) -> dict[str, dict[str, Any]]:
        return {sid: rt.scan() for sid, rt in sorted(self.studios.items())}

    # ------------------------------------------------------------- isolation
    def close_tracks(self, studio_id: str, device_ids: list[str] | None = None) -> None:
        rt = self.studios.get(studio_id)
        if rt is None:
            raise KeyError(f"未知棚: {studio_id}")
        if device_ids is None:
            device_ids = list(rt.panel.devices.keys())
        for dev in device_ids:
            rt.close_track(dev)

    def close_other_studios_tracks(self, active_studio_id: str) -> dict[str, list[str]]:
        """Close every track of every studio except the active one.

        This is the "关闭其他棚的轨道不能改变本棚工单" operation: only other
        runtimes' panels are touched; the active studio's ticket book is
        never read-modified.
        """
        closed: dict[str, list[str]] = {}
        for sid, rt in self.studios.items():
            if sid == active_studio_id:
                continue
            devs = list(rt.panel.devices.keys())
            for dev in devs:
                rt.close_track(dev)
            closed[sid] = devs
        return closed

    def ledger_snapshot(self, studio_id: str) -> dict[str, Any]:
        rt = self.studios[studio_id]
        return json.loads(json.dumps(rt.book.to_dict(), ensure_ascii=False, default=str))

    def snapshot(self) -> dict[str, Any]:
        return {"studios": {sid: rt.snapshot() for sid, rt in sorted(self.studios.items())}}

    def save_state(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"version": 1, "studios": {sid: rt.to_state() for sid, rt in self.studios.items()}},
                      fh, ensure_ascii=False, indent=2, default=str)

    @classmethod
    def load_state(cls, path: str, case_dir: str | None = None) -> "StudioSystem":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        system = cls()
        for sid, state in data.get("studios", {}).items():
            if case_dir and not state.get("case_dir"):
                state["case_dir"] = case_dir
            system.add(StudioRuntime.from_state(state))
        return system
