"""Parsing and querying device presence records (设备在场记录).

The blind fixture and real export tooling may describe presence as JSONL event
streams, JSON event lists / interval maps, or CSV exports.  This parser accepts
the common field names and Chinese/English state tokens and normalizes them to
:class:`~voicebatch.studio.types.PresenceEvent`.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from typing import Any, Iterable

from .types import PresenceEvent

STUDIO_KEYS = ("studio_id", "studio", "room_id", "room", "booth", "studio_name", "棚号", "录音棚")
DEVICE_KEYS = (
    "device_id", "device", "track_id", "track", "mic_id", "mic", "microphone",
    "channel_id", "channel", "ch", "device_name", "track_name", "话筒", "麦克风", "轨", "设备",
)
TIME_KEYS = ("t", "time", "timestamp", "ts", "at", "offset", "time_s", "time_sec", "seconds", "时刻", "时间")
PRESENT_KEYS = ("present", "is_present", "online", "connected", "attached", "active", "在场", "在线", "连接")
STATE_KEYS = ("state", "status", "event", "type", "action", "phase", "状态", "事件", "动作")

PRESENT_TOKENS = {
    "present", "online", "connected", "connect", "attached", "attach", "up", "on",
    "in", "true", "1", "yes", "ok", "active", "available", "在场", "在", "在线",
    "已连接", "连接", "插入", "上电", "正常",
}
ABSENT_TOKENS = {
    "absent", "offline", "disconnected", "disconnect", "unplugged", "unplug",
    "removed", "remove", "detached", "detach", "down", "off", "out", "false",
    "0", "no", "missing", "lost", "不在", "离线", "掉线", "失联", "断开", "拔线",
    "拔出", "移除", "断电", "缺失",
}


def _pick(d: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    # Case-insensitive fallback.
    lowered = {str(k).lower(): v for k, v in d.items()}
    for k in keys:
        if k.lower() in lowered and lowered[k.lower()] is not None:
            return lowered[k.lower()]
    return default


def parse_time(value: Any) -> float:
    """Normalize a timestamp to seconds on the session timeline."""
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        v = float(value)
        # Epoch ranges (same numeric convention everywhere):
        #   seconds ~ 1.7e9 (10 digits), milliseconds ~ 1.7e12 (13),
        #   microseconds ~ 1.7e15 (16).  Session timeline offsets are small.
        if v > 1e14:  # microseconds since epoch
            return v / 1e6
        if v > 1e11:  # milliseconds since epoch
            return v / 1e3
        return v
    s = str(value).strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        pass
    # Full ISO date-times are interpreted as UTC epoch (deterministic across
    # host time zones); clock-only forms become seconds on the session clock.
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%H:%M:%S.%f",
        "%H:%M:%S",
        "%H:%M",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            if fmt.startswith("%H"):
                return dt.hour * 3600 + dt.minute * 60 + dt.second + dt.microsecond / 1e6
            import calendar

            return float(calendar.timegm(dt.timetuple())) + dt.microsecond / 1e6
        except ValueError:
            continue
    return 0.0


ABSENT_SUBSTRINGS = (
    "unplug", "disconnect", "offline", "absent", "removed", "remove",
    "detached", "detach", "poweroff", "power_off", "lost", "missing",
    "拔线", "拔出", "拔掉", "断开", "断线", "掉线", "离线", "失联", "不在", "移除", "断电", "缺失",
)
PRESENT_SUBSTRINGS = (
    "online", "connected", "connect", "present", "attached", "attach",
    "available", "powered", "在场", "在线", "连接", "插入", "上电", "正常",
)


def parse_present(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    token = str(value).strip().lower()
    if token in PRESENT_TOKENS:
        return True
    if token in ABSENT_TOKENS:
        return False
    # Compound tokens such as "cable_unplugged" / "mic-offline" / "设备已拔线".
    if any(w in token for w in ABSENT_SUBSTRINGS) or any(w in str(value) for w in (
        "拔", "断", "离线", "不在", "失联", "移除", "断电",
    )):
        return False
    if any(w in token for w in PRESENT_SUBSTRINGS) or any(
        w in str(value) for w in ("在场", "在线", "连接", "插入", "正常")
    ):
        return True
    return None


def event_from_dict(d: dict[str, Any], source: str = "") -> PresenceEvent | None:
    studio = _pick(d, STUDIO_KEYS)
    device = _pick(d, DEVICE_KEYS)
    if device is None:
        return None
    studio_id = str(studio) if studio is not None else "default"
    device_id = str(device)
    t = parse_time(_pick(d, TIME_KEYS, 0.0))

    present = None
    for key in PRESENT_KEYS:
        if key in d:
            present = parse_present(d[key])
            if present is not None:
                break
    if present is None:
        # Try every state/event-ish field; e.g. {"state": "unknown",
        # "event": "cable_unplugged"} must still read as absent.
        for key in STATE_KEYS:
            if key in d and d[key] is not None:
                present = parse_present(d[key])
                if present is not None:
                    break
        if present is None:
            lowered = {str(k).lower(): v for k, v in d.items()}
            for key in STATE_KEYS:
                if key.lower() in lowered and lowered[key.lower()] is not None:
                    present = parse_present(lowered[key.lower()])
                    if present is not None:
                        break
    if present is None:
        # No state information at all (a bare heartbeat) means the device is
        # assumed present; an explicit but unparseable state keeps that default.
        present = True
    return PresenceEvent(
        studio_id=studio_id,
        device_id=device_id,
        t=t,
        present=present,
        source=source,
        raw=dict(d),
    )


def _events_from_json_obj(obj: Any, source: str) -> list[PresenceEvent]:
    events: list[PresenceEvent] = []
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                ev = event_from_dict(item, source)
                if ev:
                    events.append(ev)
        return events
    if isinstance(obj, dict):
        for container_key in ("events", "records", "presence", "log", "items", "data"):
            container = obj.get(container_key)
            if isinstance(container, list):
                return _events_from_json_obj(container, source)
        # Interval map: {"devices": {"mic-1": {"intervals": [...]}}} or
        # {"mic-1": [{"start":..,"end":..,"present":..}]}
        devices = obj.get("devices")
        if isinstance(devices, dict):
            for dev, payload in devices.items():
                base = {"device_id": dev}
                if isinstance(payload, dict):
                    studio = payload.get("studio_id") or payload.get("studio")
                    if studio:
                        base["studio_id"] = studio
                    intervals = payload.get("intervals") or payload.get("events") or payload.get("records")
                    if isinstance(intervals, list):
                        for iv in intervals:
                            if not isinstance(iv, dict):
                                continue
                            merged = {**base, **iv}
                            ev = event_from_dict(merged, source)
                            if ev:
                                events.append(ev)
                        continue
                    if "present" in payload or "state" in payload:
                        ev = event_from_dict({**base, **payload}, source)
                        if ev:
                            events.append(ev)
                elif isinstance(payload, list):
                    for iv in payload:
                        if isinstance(iv, dict):
                            ev = event_from_dict({**base, **iv}, source)
                            if ev:
                                events.append(ev)
        # Single event object.
        ev = event_from_dict(obj, source)
        if ev and _pick(obj, DEVICE_KEYS) is not None:
            events.append(ev)
    return events


def load_presence_file(path: str) -> list[PresenceEvent]:
    """Load one presence file (``.jsonl`` / ``.json`` / ``.csv``)."""
    low = path.lower()
    events: list[PresenceEvent] = []
    if low.endswith(".csv"):
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ev = event_from_dict(dict(row), path)
                if ev:
                    events.append(ev)
        return events
    text = open(path, "r", encoding="utf-8-sig").read()
    if low.endswith(".jsonl") or (".jsonl" in low):
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            events.extend(_events_from_json_obj(obj, path))
        return events
    # Try JSON first, then JSONL-ish fallback.
    try:
        obj = json.loads(text)
        return _events_from_json_obj(obj, path)
    except json.JSONDecodeError:
        pass
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.extend(_events_from_json_obj(json.loads(line), path))
        except json.JSONDecodeError:
            continue
    return events


PRESENCE_NAME_HINTS = ("presence", "在场", "attendance", "device", "devices", "heartbeat", "心跳", "在线")


def find_presence_files(root: str) -> list[str]:
    """Find candidate presence records under ``root`` (depth-limited)."""
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Skip generated/audition/cache directories.
        dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".git", "audition", "clips")]
        for name in filenames:
            low = name.lower()
            if not (low.endswith((".json", ".jsonl", ".csv", ".log", ".txt"))):
                continue
            if any(hint in low for hint in PRESENCE_NAME_HINTS) or name in ("presence.json", "presence.jsonl", "presence.csv"):
                found.append(os.path.join(dirpath, name))
    return sorted(set(found))


class PresenceLog:
    """Sorted presence events with point-in-time queries."""

    def __init__(self, events: Iterable[PresenceEvent] = ()):
        self.events: list[PresenceEvent] = sorted(
            events, key=lambda e: (e.studio_id, e.device_id, e.t)
        )

    @classmethod
    def load(cls, root_or_file: str) -> "PresenceLog":
        if os.path.isfile(root_or_file):
            return cls(load_presence_file(root_or_file))
        events: list[PresenceEvent] = []
        for path in find_presence_files(root_or_file):
            events.extend(load_presence_file(path))
        return cls(events)

    def for_studio(self, studio_id: str) -> "PresenceLog":
        return PresenceLog(e for e in self.events if e.studio_id == studio_id)

    def devices(self, studio_id: str | None = None) -> set[str]:
        return {
            e.device_id
            for e in self.events
            if studio_id is None or e.studio_id == studio_id
        }

    def state_at(self, studio_id: str, device_id: str, t: float) -> bool | None:
        """Last known presence state at timeline time ``t``.

        Returns ``None`` when the record has no information for the device.
        """
        state: bool | None = None
        for e in self.events:
            if e.studio_id != studio_id or e.device_id != device_id:
                continue
            if e.t <= t + 1e-9:
                state = e.present
            else:
                break
        return state

    def last_event_before(
        self, studio_id: str, device_id: str, t: float, tol: float = 0.5
    ) -> PresenceEvent | None:
        best: PresenceEvent | None = None
        for e in self.events:
            if e.studio_id != studio_id or e.device_id != device_id:
                continue
            if abs(e.t - t) <= tol and (best is None or abs(e.t - t) < abs(best.t - t)):
                best = e
        return best

    def offline_at_near(
        self, studio_id: str, device_id: str, t: float, tol: float = 0.6
    ) -> PresenceEvent | None:
        """An ``absent/offline`` event within ``tol`` seconds of ``t``."""
        best: PresenceEvent | None = None
        for e in self.events:
            if e.studio_id != studio_id or e.device_id != device_id or e.present:
                continue
            if abs(e.t - t) <= tol and (best is None or abs(e.t - t) < abs(best.t - t)):
                best = e
        return best

    def online_at_or_after(
        self, studio_id: str, device_id: str, t: float, tol: float = 5.0
    ) -> PresenceEvent | None:
        for e in self.events:
            if e.studio_id != studio_id or e.device_id != device_id or not e.present:
                continue
            if 0 <= e.t - t <= tol:
                return e
        return None

    def to_dict(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.events]

    @classmethod
    def from_dict(cls, data: list[dict[str, Any]]) -> "PresenceLog":
        return cls(PresenceEvent.from_dict(d) for d in data)
