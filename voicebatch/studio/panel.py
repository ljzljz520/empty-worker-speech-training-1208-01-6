"""The studio panel: per-device localization state for one machine/studio.

"发现失联到面板可定位不超 350 毫秒" is measured as the interval between the
detector confirming a loss and the panel stamping the affected device as
localized.  The panel keeps only current state plus a bounded event ring, so it
never accumulates audio or unbounded history.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .types import LossEvent, STATUS_ZH


@dataclass
class DevicePanelState:
    device_id: str
    channel: int | None
    label: str = ""
    state: str = "ok"          # ok | suspect | lost | silent | missing | closed
    lost_at: float | None = None
    ticket_id: str | None = None
    rms: float = 0.0
    updated_perf: float = 0.0
    localized_perf: float = 0.0
    latency_ms: float = 0.0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class Panel:
    """One duty panel bound to exactly one studio machine (本机)."""

    def __init__(self, studio_id: str, machine_id: str, device_ids: list[str] | None = None):
        self.studio_id = studio_id
        self.machine_id = machine_id
        self.devices: dict[str, DevicePanelState] = {}
        self.events: deque[dict[str, Any]] = deque(maxlen=512)
        self.localization_latencies_ms: list[float] = []
        if device_ids:
            for ch, dev in enumerate(device_ids):
                self.ensure_device(dev, ch)

    def ensure_device(self, device_id: str, channel: int | None = None, label: str = "") -> DevicePanelState:
        dev = self.devices.get(device_id)
        if dev is None:
            dev = DevicePanelState(
                device_id=device_id,
                channel=channel,
                label=label or device_id,
                updated_perf=time.perf_counter(),
            )
            self.devices[device_id] = dev
        elif channel is not None and dev.channel is None:
            dev.channel = channel
        return dev

    def apply_loss(self, event: LossEvent) -> DevicePanelState:
        """Localize a confirmed loss on the panel and stamp timing."""
        now = time.perf_counter()
        event.localized_perf = now
        if event.detected_perf == 0.0:
            event.detected_perf = now
        latency = (now - event.detected_perf) * 1000.0
        event.latency_ms  # touch property
        dev = self.ensure_device(event.device_id, event.channel)
        dev.state = "lost" if event.suggested_class == "mic_disconnect" else (
            "silent" if event.suggested_class == "actor_silence" else "suspect"
        )
        dev.lost_at = event.onset
        dev.ticket_id = None  # linked by the engine once the ticket exists
        dev.localized_perf = now
        dev.latency_ms = latency
        dev.note = event.kind
        dev.updated_perf = now
        self.localization_latencies_ms.append(latency)
        self.events.append(
            {
                "kind": "localized",
                "studio_id": self.studio_id,
                "machine_id": self.machine_id,
                "device_id": event.device_id,
                "channel": event.channel,
                "state": dev.state,
                "lost_at": event.onset,
                "latency_ms": round(latency, 4),
                "wall": time.time(),
            }
        )
        return dev

    def link_ticket(self, device_id: str, ticket_id: str, state: str | None = None) -> None:
        dev = self.devices.get(device_id)
        if dev is None:
            return
        dev.ticket_id = ticket_id
        if state:
            dev.state = state
        dev.updated_perf = time.perf_counter()
        self.events.append(
            {
                "kind": "ticket_linked",
                "device_id": device_id,
                "ticket_id": ticket_id,
                "state": dev.state,
                "wall": time.time(),
            }
        )

    def mark(self, device_id: str, state: str, note: str = "", ticket_id: str | None = None) -> None:
        dev = self.ensure_device(device_id)
        dev.state = state
        if note:
            dev.note = note
        if ticket_id:
            dev.ticket_id = ticket_id
        dev.updated_perf = time.perf_counter()
        self.events.append(
            {"kind": "state", "device_id": device_id, "state": state, "note": note,
             "ticket_id": ticket_id, "wall": time.time()}
        )

    def close_track(self, device_id: str) -> None:
        """Close one track on THIS panel only (other studios are untouched)."""
        dev = self.devices.get(device_id)
        if dev is not None:
            dev.state = "closed"
            dev.updated_perf = time.perf_counter()
            self.events.append(
                {"kind": "track_closed", "device_id": device_id, "wall": time.time()}
            )

    def locate(self, device_id: str) -> DevicePanelState | None:
        return self.devices.get(device_id)

    def snapshot(self) -> dict[str, Any]:
        return {
            "studio_id": self.studio_id,
            "machine_id": self.machine_id,
            "n_channels": len(self.devices),
            "devices": [d.to_dict() for d in self.devices.values()],
            "last_events": list(self.events)[-32:],
            "max_localization_latency_ms": (
                max(self.localization_latencies_ms) if self.localization_latencies_ms else 0.0
            ),
        }

    def render_text(self) -> str:
        lines = [
            f"录音棚 {self.studio_id} · 本机面板 {self.machine_id} · "
            f"{len(self.devices)} 路 48kHz",
            "-" * 72,
        ]
        for dev in self.devices.values():
            ch = f"ch{dev.channel + 1}" if dev.channel is not None else "ch-"
            state_zh = {
                "ok": "正常",
                "suspect": "可疑",
                "lost": "失联",
                "silent": "静默",
                "missing": "缺轨",
                "closed": "已关闭",
            }.get(dev.state, dev.state)
            extra = ""
            if dev.lost_at is not None:
                extra += f" 失联@{dev.lost_at:.3f}s"
            if dev.ticket_id:
                extra += f" 工单 {dev.ticket_id}"
            if dev.latency_ms:
                extra += f" 定位 {dev.latency_ms:.1f}ms"
            lines.append(f"[{state_zh:>2}] {dev.device_id:<10} {ch:<4}{extra}")
        return "\n".join(lines)
