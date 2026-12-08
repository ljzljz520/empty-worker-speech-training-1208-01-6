"""Ticket ledger (检修单台账) for one studio machine.

Tickets use stable dedupe keys so repeated scans of the same recording do not
duplicate orders, while every transition is appended to the ticket history.
The book is fully JSON-serializable for the stateful CLI staging flow
(initial scan -> late recording arrival -> reconciliation).
"""

from __future__ import annotations

import json
import os
from typing import Any

from .types import Ticket, TicketStatus, now_wall


class TicketBook:
    def __init__(self, studio_id: str, prefix: str | None = None):
        self.studio_id = studio_id
        self.prefix = prefix or f"STUDIO-{studio_id}"
        self.tickets: dict[str, Ticket] = {}
        self._key_index: dict[str, str] = {}
        self._seq = 0

    def _new_id(self) -> str:
        self._seq += 1
        return f"{self.prefix}-T{self._seq:04d}"

    def get_by_key(self, key: str) -> Ticket | None:
        tid = self._key_index.get(key)
        return self.tickets.get(tid) if tid else None

    def open_ticket(
        self,
        key: str,
        device_id: str,
        machine_id: str,
        kind: str,
        channel: int | None = None,
        lost_at: float | None = None,
        suggested_class: str | None = None,
        confidence: float = 0.0,
        evidence: dict[str, Any] | None = None,
        source_files: list[str] | None = None,
        force_new: bool = False,
    ) -> tuple[Ticket, bool]:
        """Create or return the ticket for ``key``.

        Returns ``(ticket, created)``.  Existing tickets are never duplicated;
        their evidence is enriched as later scans learn more.
        """
        existing = None if force_new else self.get_by_key(key)
        if existing is not None:
            existing.evidence.update(evidence or {})
            if suggested_class and existing.status == TicketStatus.OPEN.value:
                existing.suggested_class = suggested_class
                existing.kind = kind
                existing.confidence = max(existing.confidence, confidence)
            if lost_at is not None and existing.lost_at is None:
                existing.lost_at = lost_at
            if source_files:
                for p in source_files:
                    if p not in existing.source_files:
                        existing.source_files.append(p)
            existing.updated_at = now_wall()
            return existing, False

        ticket = Ticket(
            ticket_id=self._new_id(),
            studio_id=self.studio_id,
            machine_id=machine_id,
            device_id=device_id,
            channel=channel,
            kind=kind,
            status=TicketStatus.OPEN.value,
            seq=self._seq,
            lost_at=lost_at,
            suggested_class=suggested_class,
            confidence=confidence,
            evidence=evidence or {},
            source_files=list(source_files or []),
        )
        ticket.add_history("opened", f"自动开单：{kind}")
        self.tickets[ticket.ticket_id] = ticket
        self._key_index[key] = ticket.ticket_id
        ticket.evidence["_dedupe_key"] = key
        return ticket, True

    def link_key(self, key: str, ticket_id: str) -> None:
        self._key_index[key] = ticket_id

    def get(self, ticket_id: str) -> Ticket | None:
        return self.tickets.get(ticket_id)

    def require(self, ticket_id: str) -> Ticket:
        ticket = self.tickets.get(ticket_id)
        if ticket is None:
            raise KeyError(f"工单不存在: {ticket_id}")
        return ticket

    def transition(
        self,
        ticket_id: str,
        new_status: str,
        action: str,
        officer: str = "",
        note: str = "",
        **extra: Any,
    ) -> Ticket:
        ticket = self.require(ticket_id)
        ticket.status = new_status
        record = {"officer": officer, "note": note}
        record.update(extra)
        ticket.decision = record if new_status in (
            TicketStatus.DISPATCHED.value,
            TicketStatus.CANCELLED.value,
            TicketStatus.CLEARED.value,
        ) else ticket.decision
        ticket.add_history(action, note, officer=officer, **extra)
        return ticket

    def dispatch(self, ticket_id: str, officer: str = "值班员", note: str = "确认话筒失联，派修", **extra: Any) -> Ticket:
        return self.transition(
            ticket_id, TicketStatus.DISPATCHED.value, "dispatch", officer=officer, note=note, **extra
        )

    def cancel(self, ticket_id: str, officer: str = "值班员", note: str = "试听确认演员静默，撤单", **extra: Any) -> Ticket:
        return self.transition(
            ticket_id, TicketStatus.CANCELLED.value, "cancel", officer=officer, note=note, **extra
        )

    def clear_false_alarm(self, ticket_id: str, reason: str, evidence: dict[str, Any] | None = None) -> Ticket:
        ticket = self.require(ticket_id)
        ticket.status = TicketStatus.CLEARED.value
        ticket.cleared_reason = reason
        if evidence:
            ticket.evidence.update(evidence)
        ticket.add_history("auto_clear", reason, reason=reason)
        return ticket

    def open_tickets(self) -> list[Ticket]:
        return [t for t in self.tickets.values() if t.status == TicketStatus.OPEN.value]

    def actionable(self) -> list[Ticket]:
        """Tickets that still need or carry a live repair decision."""
        return [
            t
            for t in self.tickets.values()
            if t.status in (TicketStatus.OPEN.value, TicketStatus.REVIEWING.value, TicketStatus.DISPATCHED.value)
        ]

    def for_device(self, device_id: str) -> list[Ticket]:
        return [t for t in self.tickets.values() if t.device_id == device_id]

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for t in self.tickets.values():
            counts[t.status] = counts.get(t.status, 0) + 1
        counts["total"] = len(self.tickets)
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "studio_id": self.studio_id,
            "prefix": self.prefix,
            "seq": self._seq,
            "key_index": dict(self._key_index),
            "tickets": [t.to_dict() for t in self.tickets.values()],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TicketBook":
        book = cls(d["studio_id"], prefix=d.get("prefix"))
        book._seq = int(d.get("seq", 0))
        for td in d.get("tickets", []):
            ticket = Ticket.from_dict(td)
            book.tickets[ticket.ticket_id] = ticket
        book._key_index = dict(d.get("key_index", {}))
        # Rebuild any missing key index entries from evidence.
        for tid, ticket in book.tickets.items():
            key = ticket.evidence.get("_dedupe_key")
            if key and key not in book._key_index:
                book._key_index[key] = tid
        return book

    def save_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)

    @classmethod
    def load_json(cls, path: str) -> "TicketBook":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def write_ledger(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "studio_id": self.studio_id,
                    "summary": self.summary(),
                    "tickets": [t.to_dict() for t in sorted(self.tickets.values(), key=lambda t: t.seq)],
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )
        return path
