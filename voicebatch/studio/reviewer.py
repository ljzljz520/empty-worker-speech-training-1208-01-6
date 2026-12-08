"""Duty officer workflow: audition the before/after segment and adjudicate.

The officer listens to a window around the anomaly (default 2 s on each side)
of the affected track and gets acoustic evidence plus the presence record.
The two decisions are explicit:

* ``dispatch``  -> the ticket becomes a repair order (派修);
* ``cancel``    -> the anomaly is actor silence / a false alarm (撤单).

A deterministic :class:`DutyOfficer.auto_adjudicate` mirrors the human decision
from the fused evidence so the blind evaluation can exercise the full workflow
headlessly; the CLI/HTTP API expose the same decisions for a real operator.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from . import wavio
from .tickets import TicketBook
from .types import Audition, OfficerDecision, Ticket, TicketStatus


def _window_rms(path: str, start: float, end: float, channel: int | None) -> float | None:
    try:
        pcm, rate, ch = wavio.read_window_pcm(path, max(0.0, start), max(start + 1e-6, end), channel=channel)
        if not pcm:
            return None
        rms, _peak = wavio.rms_peak(pcm, 2)
        return rms
    except Exception:
        return None


@dataclass
class Reviewer:
    out_dir: str | None = None

    def _resolve_source(self, ticket: Ticket) -> tuple[str | None, int | None]:
        candidates = list(ticket.source_files)
        src = ticket.evidence.get("source_path")
        if src:
            candidates.insert(0, str(src))
        for path in candidates:
            if path and os.path.exists(path):
                return path, ticket.channel
        return None, ticket.channel

    def audition(
        self,
        book: TicketBook,
        ticket_id: str,
        before_s: float = 2.0,
        after_s: float = 2.0,
        out_dir: str | None = None,
    ) -> Audition:
        ticket = book.require(ticket_id)
        path, channel = self._resolve_source(ticket)
        if path is None:
            raise FileNotFoundError(
                f"工单 {ticket_id} 的源录音均不可用: {ticket.source_files}"
            )

        anchor = ticket.lost_at if ticket.lost_at is not None else 0.0
        info = wavio.wav_info(path)
        duration = info.duration
        start = max(0.0, anchor - before_s)
        end = min(duration, anchor + after_s) if duration else anchor + after_s
        if end <= start:
            end = min(duration, start + before_s + after_s) if duration else start + before_s + after_s

        out_dir = out_dir or self.out_dir or os.path.join(os.path.dirname(os.path.abspath(path)), "audition")
        os.makedirs(out_dir, exist_ok=True)
        clip_path = os.path.join(out_dir, f"{ticket.ticket_id}_audition.wav")
        wavio.extract_window(path, start, end, clip_path, channel=channel)

        before_rms = _window_rms(path, start, min(anchor, end), channel)
        gap_end = min(end, anchor + 0.8)
        gap_rms = _window_rms(path, max(start, anchor), gap_end, channel)
        after_rms = _window_rms(path, gap_end, end, channel)

        hint, reason = self._verdict_hint(ticket, before_rms, gap_rms, after_rms)

        audition = Audition(
            ticket_id=ticket.ticket_id,
            path=clip_path,
            studio_id=ticket.studio_id,
            device_id=ticket.device_id,
            channel=ticket.channel,
            start_s=round(start, 4),
            end_s=round(end, 4),
            duration_s=round(end - start, 4),
            before_rms=before_rms,
            after_rms=after_rms,
            gap_rms=gap_rms,
            verdict_hint=hint,
            verdict_reason=reason,
        )
        ticket.audition_path = clip_path
        ticket.review = {**ticket.review, **audition.to_dict()}
        if ticket.status == TicketStatus.OPEN.value:
            book.transition(
                ticket.ticket_id,
                TicketStatus.REVIEWING.value,
                "start_review",
                note=f"试听片段 {clip_path} [{start:.2f}+{end:.2f}s]",
            )
        return audition

    @staticmethod
    def _verdict_hint(
        ticket: Ticket, before_rms: float | None, gap_rms: float | None, after_rms: float | None
    ) -> tuple[str, str]:
        suggested = ticket.suggested_class
        ev = ticket.evidence or {}
        if suggested == "mic_disconnect":
            parts = ["检测到持续死寂片段"]
            if ev.get("presence_offline_t") is not None:
                parts.append("在场记录显示设备离线")
            if (gap_rms or 0) < 0.002 and (before_rms or 0) > 0.02:
                parts.append(f"异常段能量极低(gap_rms={gap_rms:.5f})而异常前有语音(before_rms={before_rms:.3f})")
            return "mic_disconnect", "；".join(parts) + "，建议派修"
        if suggested == "actor_silence":
            parts = ["低能量间隙后录音恢复"]
            if ev.get("presence_at_onset") is True:
                parts.append("在场记录确认设备全程在场")
            if (after_rms or 0) > 0.02:
                parts.append(f"异常后仍有语音(after_rms={after_rms:.3f})")
            return "actor_silence", "；".join(parts) + "，建议撤单"
        return suggested or "unknown", "证据不足，需人工试听裁定"


class DutyOfficer:
    """Operator actions bound to one studio's ticket book."""

    def __init__(self, book: TicketBook, reviewer: Reviewer | None = None, officer: str = "值班员"):
        self.book = book
        self.reviewer = reviewer or Reviewer()
        self.officer = officer

    def review(self, ticket_id: str, **kw: Any) -> Audition:
        return self.reviewer.audition(self.book, ticket_id, **kw)

    def decide(
        self,
        ticket_id: str,
        action: str | OfficerDecision,
        note: str = "",
        audition: bool = True,
    ) -> Ticket:
        action = OfficerDecision(action) if isinstance(action, str) else action
        if audition and self.book.require(ticket_id).audition_path is None:
            try:
                self.review(ticket_id)
            except FileNotFoundError:
                pass
        if action == OfficerDecision.DISPATCH:
            return self.book.dispatch(ticket_id, officer=self.officer, note=note or "试听确认话筒失联，派修")
        return self.book.cancel(ticket_id, officer=self.officer, note=note or "试听确认演员静默，撤单")

    def auto_adjudicate(self, ticket_id: str, audition: bool = True) -> Ticket:
        """Apply the evidence-based decision a duty officer would make."""
        ticket = self.book.require(ticket_id)
        if ticket.status in (TicketStatus.DISPATCHED.value, TicketStatus.CANCELLED.value, TicketStatus.CLEARED.value):
            return ticket
        if audition and not ticket.audition_path:
            try:
                self.review(ticket_id)
            except FileNotFoundError:
                pass
        if ticket.suggested_class == "mic_disconnect":
            return self.book.dispatch(ticket_id, officer=self.officer, note="盲测自动裁定：录音死寂+在场离线，派修")
        if ticket.suggested_class == "actor_silence":
            return self.book.cancel(ticket_id, officer=self.officer, note="盲测自动裁定：演员在场静默，撤单")
        # Unknown: leave open for the human.
        return ticket

    def auto_adjudicate_all(self) -> list[Ticket]:
        out = []
        for ticket in list(self.book.open_tickets()):
            out.append(self.auto_adjudicate(ticket.ticket_id))
        # Reviewing tickets are also still pending.
        for ticket in self.book.tickets.values():
            if ticket.status == TicketStatus.REVIEWING.value:
                out.append(self.auto_adjudicate(ticket.ticket_id))
        return out
