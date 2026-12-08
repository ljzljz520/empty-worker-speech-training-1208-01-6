"""Real-time block detector: sustained dead episodes vs actor silence.

The state machine consumes one energy block (20 ms by default) per track and
emits episode lifecycle events as soon as a dead run is confirmed
(``confirm_blocks`` consecutive near-zero blocks), so discovery -> panel
localization stays far below the 350 ms budget.

Classification fuses the acoustic shape with the device presence record:

* persistent digital-dead onset (and/or an offline presence event) after
  normal speech  -> ``mic_disconnect`` (拔线/话筒失联);
* a bounded low-energy gap that recovers, with the device present throughout
  and speech on both sides -> ``actor_silence`` (在场静默);
* a track that has no recording yet -> ``late_track`` handled by the runtime.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .presence import PresenceLog
from .types import TicketKind

DEAD_RMS = 0.0010        # ~ -60 dBFS; exact PCM zeros are 0.0
QUIET_RMS = 0.020        # below this a block is "very quiet"
CONFIRM_BLOCKS = 5       # 100 ms @20 ms before declaring a loss
MIN_EPISODE_BLOCKS = 4
SPEECH_LOOKBACK_S = 1.0
PRESENCE_TOL_S = 0.6


@dataclass
class Episode:
    key: str
    device_id: str
    channel: int | None
    start_t: float                 # coarse first dead/quiet block time
    start_sample_refined: float | None = None
    confirmed_t: float = 0.0       # timeline time at confirmation
    confirmed_perf: float = 0.0
    end_t: float | None = None     # recovery time, None => persists to EOF
    n_blocks: int = 0
    dead_blocks: int = 0
    zero_blocks: int = 0
    min_rms: float = 1.0
    mean_rms: float = 0.0
    prev_rms: float = 0.0
    next_rms: float | None = None
    has_speech_before: bool = False
    has_speech_after: bool = False
    kind_hint: str = TicketKind.MIC_LOSS.value
    suggested_class: str | None = None
    confidence: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        end = self.end_t if self.end_t is not None else self.confirmed_t + self.n_blocks * 0.02
        return max(0.0, end - self.start_t)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class TrackMonitor:
    """Per-track online energy state machine (bounded memory)."""

    def __init__(
        self,
        device_id: str,
        channel: int | None = None,
        block_s: float = 0.02,
        confirm_blocks: int = CONFIRM_BLOCKS,
    ):
        self.device_id = device_id
        self.channel = channel
        self.block_s = block_s
        self.confirm_blocks = confirm_blocks
        self.loud_ema = 0.20
        self._state = "live"          # live | dead
        self._run: Episode | None = None
        self._run_sum = 0.0
        self._run_dead = 0
        self._run_zero = 0
        self._run_min = 1.0
        self._run_start_t = 0.0
        self._run_start_index = 0
        self._last_rms = 0.0
        self._last_loud_index = -10_000
        self._run_last_loud_index = -10_000
        self._speech_after_seen = False
        self._block_index = 0
        self.episodes: list[Episode] = []

    def _dead_threshold(self) -> float:
        return max(DEAD_RMS, 0.04 * self.loud_ema)

    def _speech_before_run(self) -> bool:
        """Whether loud/speech material fell within ~1 s before the run."""
        return self._run_start_index - self._run_last_loud_index <= 50

    def push(self, t: float, rms: float, peak: float = 0.0) -> list[tuple[str, Episode]]:
        """Feed one block; return ``[("confirmed"|"ended", Episode)]`` events."""
        events: list[tuple[str, Episode]] = []
        self._block_index += 1
        # Adapt the loud reference to active material and remember the most
        # recent loud block.  The speech-before-run judgement compares this
        # against the run start, so a whole-second index boundary inside the
        # dead run cannot erase pre-onset speech memory.
        if rms > QUIET_RMS:
            self.loud_ema = 0.92 * self.loud_ema + 0.08 * max(rms, 0.05)
            self._last_loud_index = self._block_index
        dead_thresh = self._dead_threshold()
        is_dead = rms <= dead_thresh
        is_zero = rms <= DEAD_RMS

        if self._state == "live":
            if is_dead:
                self._state = "dead"
                self._run_start_t = t
                self._run_start_index = self._block_index
                self._run_last_loud_index = self._last_loud_index
                self._run = None
                self._run_sum = rms
                self._run_dead = 1
                self._run_zero = 1 if is_zero else 0
                self._run_min = rms
                self._run_prev_rms = self._last_rms  # type: ignore[attr-defined]
                self._run_count = 1  # type: ignore[attr-defined]
            self._last_rms = rms
            return events

        # Currently inside a low run.
        assert self._state == "dead"
        self._run_sum += rms
        self._run_count += 1  # type: ignore[attr-defined]
        self._run_dead += 1 if is_dead else 0
        self._run_zero += 1 if is_zero else 0
        self._run_min = min(self._run_min, rms)

        if is_dead:
            count = self._run_count  # type: ignore[attr-defined]
            if self._run is None and count >= self.confirm_blocks:
                ep = Episode(
                    key=f"{self.device_id}|loss@{round(self._run_start_t / self.block_s)}",
                    device_id=self.device_id,
                    channel=self.channel,
                    start_t=self._run_start_t,
                    confirmed_t=t,
                    confirmed_perf=time.perf_counter(),
                    n_blocks=count,
                    dead_blocks=self._run_dead,
                    zero_blocks=self._run_zero,
                    min_rms=self._run_min,
                    mean_rms=self._run_sum / count,
                    prev_rms=getattr(self, "_run_prev_rms", 0.0),
                    has_speech_before=self._speech_before_run(),
                )
                self._run = ep
                self.episodes.append(ep)
                events.append(("confirmed", ep))
            elif self._run is not None:
                ep = self._run
                ep.n_blocks = count
                ep.dead_blocks = self._run_dead
                ep.zero_blocks = self._run_zero
                ep.min_rms = self._run_min
                ep.mean_rms = self._run_sum / count
            self._last_rms = rms
            return events

        # Block is loud again -> the low run recovered.
        count = self._run_count  # type: ignore[attr-defined]
        if self._run is not None:
            ep = self._run
            ep.end_t = t
            ep.n_blocks = count
            ep.dead_blocks = self._run_dead
            ep.zero_blocks = self._run_zero
            ep.min_rms = self._run_min
            ep.mean_rms = self._run_sum / count
            ep.next_rms = rms
            ep.has_speech_after = rms > QUIET_RMS
            events.append(("ended", ep))
        elif count >= MIN_EPISODE_BLOCKS:
            # A short sub-confirmation quiet gap that still is a usable pause.
            ep = Episode(
                key=f"{self.device_id}|gap@{round(self._run_start_t / self.block_s)}",
                device_id=self.device_id,
                channel=self.channel,
                start_t=self._run_start_t,
                confirmed_t=self._run_start_t,
                end_t=t,
                n_blocks=count,
                dead_blocks=self._run_dead,
                zero_blocks=self._run_zero,
                min_rms=self._run_min,
                mean_rms=self._run_sum / count,
                prev_rms=getattr(self, "_run_prev_rms", 0.0),
                next_rms=rms,
                has_speech_before=self._speech_before_run(),
                has_speech_after=rms > QUIET_RMS,
            )
            self.episodes.append(ep)
            events.append(("ended", ep))
        self._state = "live"
        self._run = None
        self._last_rms = rms
        return events

    def finish(self) -> list[tuple[str, Episode]]:
        """Close a run that persists to end of stream."""
        events: list[tuple[str, Episode]] = []
        if self._state == "dead":
            count = getattr(self, "_run_count", 0)
            if self._run is not None:
                ep = self._run
                ep.n_blocks = count
                ep.dead_blocks = self._run_dead
                ep.zero_blocks = self._run_zero
                ep.min_rms = self._run_min
                ep.mean_rms = self._run_sum / max(1, count)
                events.append(("ended", ep))
            elif count >= MIN_EPISODE_BLOCKS:
                ep = Episode(
                    key=f"{self.device_id}|loss@{round(self._run_start_t / self.block_s)}",
                    device_id=self.device_id,
                    channel=self.channel,
                    start_t=self._run_start_t,
                    confirmed_t=self._run_start_t + count * self.block_s,
                    n_blocks=count,
                    dead_blocks=self._run_dead,
                    zero_blocks=self._run_zero,
                    min_rms=self._run_min,
                    mean_rms=self._run_sum / max(1, count),
                    prev_rms=getattr(self, "_run_prev_rms", 0.0),
                    has_speech_before=self._speech_before_run(),
                )
                self.episodes.append(ep)
                events.append(("ended", ep))
            self._state = "live"
            self._run = None
        return events


def classify_episode(
    ep: Episode,
    presence: PresenceLog | None,
    studio_id: str,
    device_id: str,
    duration_s: float | None = None,
) -> tuple[str, str, float, dict[str, Any]]:
    """Return ``(kind, suggested_class, confidence, evidence)`` for an episode."""
    total = max(1, ep.n_blocks)
    zero_fraction = ep.zero_blocks / total
    dead_fraction = ep.dead_blocks / total
    recovered = ep.end_t is not None
    offline = None
    presence_at_onset: bool | None = None
    if presence is not None:
        presence_at_onset = presence.state_at(studio_id, device_id, ep.start_t)
        offline = presence.offline_at_near(studio_id, device_id, ep.start_t, PRESENCE_TOL_S)

    evidence: dict[str, Any] = {
        "start_t": round(ep.start_t, 4),
        "end_t": ep.end_t,
        "duration_s": round(ep.duration_s, 4),
        "n_blocks": ep.n_blocks,
        "zero_fraction": round(zero_fraction, 3),
        "dead_fraction": round(dead_fraction, 3),
        "min_rms": round(ep.min_rms, 6),
        "mean_rms": round(ep.mean_rms, 6),
        "prev_rms": round(ep.prev_rms, 4),
        "next_rms": ep.next_rms,
        "recovered": recovered,
        "speech_before": ep.has_speech_before,
        "speech_after": ep.has_speech_after,
        "presence_at_onset": presence_at_onset,
        "presence_offline_t": offline.t if offline else None,
    }

    # Conclusive cable-pull signature that does not require loud speech in
    # the final second: a near-digital-dead run persisting to EOF for at least
    # 0.5 s together with an offline presence event at the onset.  Digital
    # silence plus the presence record is decisive even when the actor was
    # already quiet (room tone only) immediately before the pull.
    if (
        not recovered
        and offline is not None
        and zero_fraction >= 0.8
        and ep.duration_s >= 0.5
    ):
        return TicketKind.MIC_LOSS.value, "mic_disconnect", 0.97, evidence

    # Strong unplug signature: near-digital-dead onset that never recovers,
    # backed by an offline presence record or overwhelmingly zero samples.
    persistent_dead = (not recovered) or (
        duration_s is not None and ep.end_t is not None and (duration_s - ep.end_t) < 0.25
        and ep.duration_s >= 0.5
    )
    if (
        not recovered
        and ep.has_speech_before
        and (zero_fraction >= 0.75 or dead_fraction >= 0.9)
        and (offline is not None or presence_at_onset is False or zero_fraction >= 0.95)
    ):
        conf = 0.97 if offline is not None else 0.9
        return TicketKind.MIC_LOSS.value, "mic_disconnect", conf, evidence

    # Persistent dead to EOF with an offline record is unplug even if the
    # zero fraction is moderate (cable noise / stuck level).
    if not recovered and offline is not None and ep.has_speech_before:
        return TicketKind.MIC_LOSS.value, "mic_disconnect", 0.95, evidence

    # Bounded gap that recovers with the device present and speech around it:
    # the actor was silent, the microphone was alive.
    if recovered and ep.has_speech_before and (ep.has_speech_after or ep.next_rms is not None):
        if presence_at_onset is not False and offline is None:
            conf = 0.9 if presence_at_onset is True else 0.75
            return TicketKind.ACTOR_SILENCE.value, "actor_silence", conf, evidence

    # Dead to EOF but presence still claims the device is there: ambiguous;
    # default to suspected mic loss for the officer to adjudicate.  A short
    # ambient-only tail (room tone, no digital-zero blocks, level around the
    # noise floor) is a session/actor tail pause rather than a cable pull.
    if not recovered:
        ambient_tail = (
            ep.duration_s < 0.6
            and zero_fraction < 0.5
            and ep.mean_rms > DEAD_RMS
            and ep.min_rms > DEAD_RMS * 0.5
        )
        if ambient_tail:
            return TicketKind.ACTOR_SILENCE.value, "actor_silence", 0.6, evidence
        return TicketKind.MIC_LOSS.value, "mic_disconnect", 0.55, evidence

    # Short recovered low-energy gap without speech context: actor pause.
    return TicketKind.ACTOR_SILENCE.value, "actor_silence", 0.6, evidence
