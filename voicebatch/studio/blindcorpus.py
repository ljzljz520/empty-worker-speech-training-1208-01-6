"""Deterministic blind-test corpus for the studio ticket system.

The blind set contains exactly three families, 12 segments each:

* ``present_silence`` — the actor is present (presence records all-online) but
  stops performing for a bounded gap; room tone continues and speech returns;
* ``unplug`` — one microphone cable is pulled at a known time: normal speech
  before, digital-dead signal after, and an offline presence event at the
  same instant;
* ``late_track`` — the target track's normal recording has not returned at
  opening (the file is absent from the ``initial`` stage); the complete healthy
  recording arrives in the ``final`` stage and must clear the local false alarm.

Every segment is eight 48 kHz / 16-bit mono tracks plus presence records and a
``truth.json`` used only by the evaluator (detection never reads labels).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any

from . import wavio
from .types import BLIND_EACH, N_CHANNELS, SAMPLE_RATE, ScenarioClass


@dataclass
class SegmentSpec:
    segment_id: str
    cls: str
    index: int
    dir: str
    studio_id: str
    device_id: str
    channel: int
    loss_time: float
    duration_s: float
    seed: int
    truth: dict[str, Any] = field(default_factory=dict)
    initial_dir: str | None = None
    final_dir: str | None = None
    target_wav: str | None = None

    def to_index(self) -> dict[str, Any]:
        d = asdict(self)
        return d


class _LCG:
    """Tiny deterministic PRNG (fast, no random module overhead per sample)."""

    __slots__ = ("state",)

    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFF

    def random(self) -> float:
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state / 4294967296.0


def _voice_intervals(duration: float, rng: _LCG, *, exclude: tuple[float, float] | None = None,
                     before_only: float | None = None) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    t = 0.12
    while t < duration - 0.15:
        length = 0.25 + rng.random() * 0.55
        end = min(duration - 0.08, t + length)
        intervals.append((round(t, 4), round(end, 4)))
        t = end + 0.08 + rng.random() * 0.22
    if before_only is not None:
        intervals = [(a, min(b, before_only - 0.02)) for a, b in intervals if a < before_only - 0.05]
        intervals = [(a, b) for a, b in intervals if b - a > 0.05]
    if exclude is not None:
        g0, g1 = exclude
        kept: list[tuple[float, float]] = []
        for a, b in intervals:
            if b <= g0 or a >= g1:
                kept.append((a, b))
            else:
                if a < g0 - 0.03:
                    kept.append((a, g0 - 0.03))
                if b > g1 + 0.03:
                    kept.append((g1 + 0.03, b))
        intervals = [(a, b) for a, b in kept if b - a > 0.05]
    return intervals


def _render_track(
    path: str,
    *,
    seed: int,
    channel: int,
    duration_s: float,
    intervals: list[tuple[float, float]],
    dead_from: float | None = None,
    room_amp: float = 0.006,
    voice_amp: float = 0.30,
    rate: int = SAMPLE_RATE,
) -> str:
    import array

    rng = _LCG(seed)
    n = int(round(duration_s * rate))
    f0 = 150.0 + 38.0 * (channel % 8) + (seed % 7) * 3.0
    phase = (seed * 0.013) % (2 * 3.14159265)
    syl_hz = 3.0 + (seed % 4) * 0.7
    frames = array.array("h", [0]) * n
    interval_idx = 0
    intervals_sorted = sorted(intervals)
    dead_frame = int(round(dead_from * rate)) if dead_from is not None else n + 1

    for i in range(n):
        t = i / rate
        if i >= dead_frame:
            frames[i] = 0
            continue
        # Advance through voice intervals.
        while interval_idx < len(intervals_sorted) and t > intervals_sorted[interval_idx][1]:
            interval_idx += 1
        in_voice = False
        edge_env = 0.0
        if interval_idx < len(intervals_sorted):
            a, b = intervals_sorted[interval_idx]
            if a <= t <= b:
                in_voice = True
                edge = min(t - a, b - t)
                edge_env = min(1.0, edge / 0.03)
        # Room tone + mains hum always present (including actor silence gaps).
        room = (rng.random() * 2.0 - 1.0) * room_amp
        room += 0.0016 * math.sin(2.0 * math.pi * 50.0 * t + phase)
        val = room
        if in_voice:
            syl = 0.55 + 0.45 * math.sin(2.0 * math.pi * syl_hz * t + phase * 2.0)
            vib = 1.0 + 0.004 * math.sin(2.0 * math.pi * 5.5 * t)
            voice = (
                0.72 * math.sin(2.0 * math.pi * f0 * vib * t + phase)
                + 0.28 * math.sin(2.0 * math.pi * f0 * 1.5 * vib * t + phase * 1.7)
            )
            val += voice_amp * syl * edge_env * voice
        pcm = int(max(-1.0, min(1.0, val)) * 32767)
        frames[i] = pcm

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    wavio.write_wav(path, frames.tobytes(), rate, channels=1)
    return path


def _write_presence(path: str, studio_id: str, duration_s: float, target_device: str,
                    cls: ScenarioClass, rng: _LCG, all_devices: list[str]) -> None:
    lines: list[str] = []
    step = 0.25
    t = 0.0
    while t <= duration_s + 1e-6:
        for dev in all_devices:
            if cls is ScenarioClass.UNPLUG and dev == target_device:
                continue  # target gets its own present-until-loss + offline event
            lines.append(json.dumps({
                "studio_id": studio_id, "device_id": dev, "t": round(t, 3),
                "state": "present", "heartbeat": True,
            }, ensure_ascii=False))
        t = round(t + step, 3)
    if cls is ScenarioClass.UNPLUG:
        # Present heartbeats for the target up to the unplug instant are added
        # by the caller via the loss time; here we emit the offline event.
        pass
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _write_unplug_presence(path: str, studio_id: str, duration_s: float, target_device: str,
                           loss_t: float, all_devices: list[str]) -> None:
    lines: list[str] = []
    step = 0.2
    t = 0.0
    while t < loss_t - 1e-6:
        for dev in all_devices:
            lines.append(json.dumps({
                "studio_id": studio_id, "device_id": dev, "t": round(t, 3),
                "state": "present", "heartbeat": True,
            }, ensure_ascii=False))
        t = round(t + step, 3)
    lines.append(json.dumps({
        "studio_id": studio_id, "device_id": target_device, "t": round(loss_t, 3),
        "state": "offline", "event": "cable_unplugged",
    }, ensure_ascii=False))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _write_case_manifest(dir_path: str, studio_id: str, segment_id: str, cls: str,
                         duration_s: float, existing_files: dict[int, str]) -> None:
    devices = []
    for ch in range(N_CHANNELS):
        fname = f"track_{ch:02d}.wav"
        rel = f"audio/{fname}"
        devices.append({
            "device_id": f"mic-{ch + 1}",
            "channel": ch,
            "file": rel if ch in existing_files else rel,
            "present": ch in existing_files,
        })
    manifest = {
        "studio_id": studio_id,
        "segment_id": segment_id,
        "class": cls,
        "sample_rate": SAMPLE_RATE,
        "channels": N_CHANNELS,
        "duration_s": duration_s,
        "expected_devices": devices,
    }
    with open(os.path.join(dir_path, "case.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)


def _write_truth(dir_path: str, truth: dict[str, Any]) -> None:
    with open(os.path.join(dir_path, "truth.json"), "w", encoding="utf-8") as fh:
        json.dump(truth, fh, ensure_ascii=False, indent=2)


def generate_blind_case(
    root: str,
    n_each: int = BLIND_EACH,
    duration_s: float = 3.0,
    seed: int = 20261208,
    include_multi_studio: bool = True,
) -> list[SegmentSpec]:
    """Generate the 36-segment blind corpus (or ``n_each`` per family)."""
    os.makedirs(root, exist_ok=True)
    specs: list[SegmentSpec] = []
    all_devices = [f"mic-{c + 1}" for c in range(N_CHANNELS)]
    families = [
        (ScenarioClass.PRESENT_SILENCE, "present_silence"),
        (ScenarioClass.UNPLUG, "unplug"),
        (ScenarioClass.LATE_TRACK, "late_track"),
    ]
    seg_index = 0
    for family, cls_name in families:
        for i in range(n_each):
            rng = _LCG(seed * 1000 + seg_index * 97 + 1)
            channel = (seg_index * 3 + i) % N_CHANNELS  # spread devices
            device_id = f"mic-{channel + 1}"
            loss_t = round(0.9 + rng.random() * max(0.4, duration_s - 1.8), 3)
            seg_id = f"seg_{seg_index:02d}_{cls_name}"
            seg_dir = os.path.join(root, seg_id)
            seg_seed = seed + seg_index * 131

            truth = {
                "segment_id": seg_id,
                "class": cls_name,
                "studio_id": f"STUDIO-{seg_index:02d}",
                "device_id": device_id,
                "channel": channel,
                "loss_time": loss_t,
                "duration_s": duration_s,
                "seed": seg_seed,
                "n_each_per_family": n_each,
            }
            studio_id = truth["studio_id"]

            if family is ScenarioClass.LATE_TRACK:
                spec = self_generate_late(
                    seg_dir=seg_dir, seg_id=seg_id, studio_id=studio_id, cls_name=cls_name,
                    channel=channel, device_id=device_id, loss_t=loss_t, duration_s=duration_s,
                    seed=seg_seed, rng=rng, all_devices=all_devices, truth=truth,
                )
            else:
                audio_dir = os.path.join(seg_dir, "audio")
                os.makedirs(audio_dir, exist_ok=True)
                gap = (round(loss_t - 0.45, 3), round(loss_t + 0.45, 3))
                for ch in range(N_CHANNELS):
                    path = os.path.join(audio_dir, f"track_{ch:02d}.wav")
                    ch_rng = _LCG(seg_seed + ch * 7919)
                    if family is ScenarioClass.PRESENT_SILENCE and ch == channel:
                        intervals = _voice_intervals(duration_s, ch_rng, exclude=gap)
                        _render_track(path, seed=seg_seed + ch * 17, channel=ch,
                                       duration_s=duration_s, intervals=intervals)
                    elif family is ScenarioClass.UNPLUG and ch == channel:
                        intervals = _voice_intervals(duration_s, ch_rng, before_only=loss_t)
                        _render_track(path, seed=seg_seed + ch * 17, channel=ch,
                                       duration_s=duration_s, intervals=intervals, dead_from=loss_t)
                    else:
                        intervals = _voice_intervals(duration_s, ch_rng)
                        _render_track(path, seed=seg_seed + ch * 17, channel=ch,
                                       duration_s=duration_s, intervals=intervals)
                existing = {ch: f"audio/track_{ch:02d}.wav" for ch in range(N_CHANNELS)}
                _write_case_manifest(seg_dir, studio_id, seg_id, cls_name, duration_s, existing)
                if family is ScenarioClass.UNPLUG:
                    _write_unplug_presence(os.path.join(seg_dir, "presence.jsonl"), studio_id,
                                           duration_s, device_id, loss_t, all_devices)
                else:
                    _write_presence(os.path.join(seg_dir, "presence.jsonl"), studio_id,
                                   duration_s, device_id, family, _LCG(seg_seed), all_devices)
                _write_truth(seg_dir, truth)
                spec = SegmentSpec(
                    segment_id=seg_id, cls=cls_name, index=seg_index, dir=seg_dir,
                    studio_id=studio_id, device_id=device_id, channel=channel,
                    loss_time=loss_t, duration_s=duration_s, seed=seg_seed, truth=truth,
                    target_wav=os.path.join(audio_dir, f"track_{channel:02d}.wav"),
                )
            specs.append(spec)
            seg_index += 1

    with open(os.path.join(root, "blind_index.json"), "w", encoding="utf-8") as fh:
        json.dump({"seed": seed, "n_each": n_each, "duration_s": duration_s,
                   "segments": [s.to_index() for s in specs]}, fh, ensure_ascii=False, indent=2)

    if include_multi_studio:
        generate_isolation_fixture(os.path.join(root, "multi"), duration_s=max(1.6, min(duration_s, 2.0)), seed=seed + 777)
    return specs


def self_generate_late(**kw: Any) -> SegmentSpec:
    """Build the two-stage late-track segment (initial missing -> final healthy)."""
    seg_dir = kw["seg_dir"]
    seg_id = kw["seg_id"]
    studio_id = kw["studio_id"]
    cls_name = kw["cls_name"]
    channel = kw["channel"]
    device_id = kw["device_id"]
    loss_t = kw["loss_t"]
    duration_s = kw["duration_s"]
    seg_seed = kw["seed"]
    rng = kw["rng"]
    all_devices = kw["all_devices"]
    truth = kw["truth"]

    initial_dir = os.path.join(seg_dir, "initial")
    final_dir = os.path.join(seg_dir, "final")
    init_audio = os.path.join(initial_dir, "audio")
    final_audio = os.path.join(final_dir, "audio")
    os.makedirs(init_audio, exist_ok=True)
    os.makedirs(final_audio, exist_ok=True)

    for stage_dir, audio_dir, target_present in ((initial_dir, init_audio, False), (final_dir, final_audio, True)):
        existing: dict[int, str] = {}
        for ch in range(N_CHANNELS):
            fname = f"track_{ch:02d}.wav"
            path = os.path.join(audio_dir, fname)
            if ch == channel and not target_present:
                continue  # the late supplementary track has not returned yet
            existing[ch] = f"audio/{fname}"
            ch_rng = _LCG(seg_seed + ch * 7919 + (1 if target_present else 0))
            intervals = _voice_intervals(duration_s, ch_rng)
            _render_track(path, seed=seg_seed + ch * 17 + (999 if target_present else 0),
                          channel=ch, duration_s=duration_s, intervals=intervals)
        _write_case_manifest(stage_dir, studio_id, f"{seg_id}:{ 'final' if target_present else 'initial'}",
                             cls_name, duration_s, existing)
        # Manifest must still list the expected (currently missing) target file.
        manifest_path = os.path.join(stage_dir, "case.json")
        with open(manifest_path, "r", encoding="utf-8") as fh:
            man = json.load(fh)
        for dev in man["expected_devices"]:
            if dev["channel"] == channel:
                dev["present"] = target_present
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(man, fh, ensure_ascii=False, indent=2)
        _write_presence(os.path.join(stage_dir, "presence.jsonl"), studio_id,
                        duration_s, device_id, ScenarioClass.LATE_TRACK, _LCG(seg_seed), all_devices)

    arrival = {
        "segment_id": seg_id,
        "device_id": device_id,
        "channel": channel,
        "arrived_stage": "final",
        "arrived_at_s": round(duration_s * 0.6, 3),
        "recording": f"final/audio/track_{channel:02d}.wav",
        "normal": True,
    }
    with open(os.path.join(seg_dir, "arrivals.json"), "w", encoding="utf-8") as fh:
        json.dump(arrival, fh, ensure_ascii=False, indent=2)
    _write_truth(seg_dir, {**truth, "initial_dir": initial_dir, "final_dir": final_dir,
                           "arrival": arrival})
    return SegmentSpec(
        segment_id=seg_id, cls=cls_name, index=truth.get("index", 0), dir=seg_dir,
        studio_id=studio_id, device_id=device_id, channel=channel, loss_time=loss_t,
        duration_s=duration_s, seed=seg_seed, truth=truth,
        initial_dir=initial_dir, final_dir=final_dir,
        target_wav=os.path.join(final_audio, f"track_{channel:02d}.wav"),
    )


def generate_isolation_fixture(root: str, duration_s: float = 2.0, seed: int = 424242) -> dict[str, str]:
    """Two studios A/B, each with eight tracks and one real unplug event."""
    os.makedirs(root, exist_ok=True)
    paths: dict[str, str] = {}
    for studio, target_ch, loss_t in (("A", 2, 0.9), ("B", 5, 1.25)):
        sdir = os.path.join(root, f"studio_{studio}")
        audio = os.path.join(sdir, "audio")
        os.makedirs(audio, exist_ok=True)
        seg_seed = seed + (0 if studio == "A" else 1000)
        all_devices = [f"mic-{c + 1}" for c in range(N_CHANNELS)]
        for ch in range(N_CHANNELS):
            path = os.path.join(audio, f"track_{ch:02d}.wav")
            rng = _LCG(seg_seed + ch * 7919)
            if ch == target_ch:
                intervals = _voice_intervals(duration_s, rng, before_only=loss_t)
                _render_track(path, seed=seg_seed + ch * 17, channel=ch,
                              duration_s=duration_s, intervals=intervals, dead_from=loss_t)
            else:
                intervals = _voice_intervals(duration_s, rng)
                _render_track(path, seed=seg_seed + ch * 17, channel=ch,
                              duration_s=duration_s, intervals=intervals)
        existing = {ch: f"audio/track_{ch:02d}.wav" for ch in range(N_CHANNELS)}
        _write_case_manifest(sdir, studio, f"isolation-{studio}", "unplug", duration_s, existing)
        _write_unplug_presence(os.path.join(sdir, "presence.jsonl"), studio, duration_s,
                               f"mic-{target_ch + 1}", loss_t, all_devices)
        truth = {
            "studio_id": studio, "device_id": f"mic-{target_ch + 1}", "channel": target_ch,
            "loss_time": loss_t, "duration_s": duration_s,
        }
        _write_truth(sdir, truth)
        paths[studio] = sdir
    return paths
