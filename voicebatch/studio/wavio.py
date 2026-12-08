"""Tolerant, streaming WAV helpers for 48 kHz track review.

The hot path uses :mod:`audioop` (a C extension in Python 3.11) for RMS/peak
so eight 48 kHz tracks can be reviewed with a large margin under the 350 ms
localization budget.  Every function has a pure-Python fallback so the package
still imports/runs on interpreters where ``audioop`` is unavailable.

Audio is always processed in small blocks; whole recordings are never decoded
into Python float lists, which keeps resident memory flat over a 20 minute
session.
"""

from __future__ import annotations

import array
import io
import math
import sys
import wave
import warnings
from dataclasses import dataclass
from typing import Iterator

warnings.filterwarnings("ignore", category=DeprecationWarning, module="audioop")

try:  # pragma: no cover - depends on interpreter
    import audioop as _audioop
except ImportError:  # Python 3.13+ removed audioop
    _audioop = None

PCM16_MAX = 32768.0


@dataclass(frozen=True)
class WavInfo:
    path: str
    channels: int
    sample_width: int  # bytes per sample (1, 2 or 4)
    framerate: int
    frames: int

    @property
    def duration(self) -> float:
        return self.frames / self.framerate if self.framerate else 0.0


@dataclass(frozen=True)
class ChannelBlock:
    t: float          # block start on the timeline, seconds
    rms: float        # normalized RMS in [0, 1]
    peak: float       # normalized peak absolute sample in [0, 1]


@dataclass(frozen=True)
class BlockSet:
    t: float
    channels: tuple[ChannelBlock, ...]


def wav_info(path: str) -> WavInfo:
    with wave.open(path, "rb") as wf:
        return WavInfo(
            path=path,
            channels=wf.getnchannels(),
            sample_width=wf.getsampwidth(),
            framerate=wf.getframerate(),
            frames=wf.getnframes(),
        )


def _signed16_bytes(data: bytes, width: int) -> bytes:
    """Normalize a PCM fragment to little-endian signed 16-bit."""
    if width == 2:
        return data
    if _audioop is not None:
        return _audioop.lin2lin(data, width, 2)
    # Pure-python fallback for 8/32-bit -> 16-bit.
    if width == 1:
        arr = array.array("B")
        arr.frombytes(data)
        out = array.array("h", ((b - 128) * 256 for b in arr))
        if sys.byteorder != "little":
            out.byteswap()
        return out.tobytes()
    if width == 4:
        arr = array.array("i")
        arr.frombytes(data[: len(data) // 4 * 4])
        if sys.byteorder != "little":
            arr.byteswap()
        out = array.array("h", (max(-32768, min(32767, s // 65536)) for s in arr))
        if sys.byteorder != "little":
            out.byteswap()
        return out.tobytes()
    raise ValueError(f"unsupported sample width {width}")


def rms_peak(data: bytes, width: int) -> tuple[float, float]:
    """Return normalized (rms, peak) for one channel's PCM fragment."""
    if not data:
        return 0.0, 0.0
    if _audioop is not None:
        try:
            rms_int = _audioop.rms(data, width)
            mn, mx = _audioop.minmax(data, width)
            peak_int = max(abs(mn), abs(mx))
            scale = float(1 << (8 * width - 1)) if width in (1, 2, 4) else 32768.0
            if width == 1:
                # 8-bit WAV is unsigned; audioop treats it as signed.
                rms_int = _audioop.rms(_audioop.bias(data, 1, -128), 1)
                mn2, mx2 = _audioop.minmax(_audioop.bias(data, 1, -128), 1)
                peak_int = max(abs(mn2), abs(mx2))
                scale = 128.0
            return min(1.0, rms_int / scale), min(1.0, peak_int / scale)
        except Exception:
            pass
    return _rms_peak_py(data, width)


def _rms_peak_py(data: bytes, width: int) -> tuple[float, float]:
    if width == 2:
        arr = array.array("h")
        arr.frombytes(data[: len(data) // 2 * 2])
        if sys.byteorder != "little":
            arr.byteswap()
        samples = arr
        scale = 32768.0
    elif width == 1:
        arr = array.array("B")
        arr.frombytes(data)
        samples = (b - 128 for b in arr)
        scale = 128.0
    elif width == 4:
        arr = array.array("i")
        arr.frombytes(data[: len(data) // 4 * 4])
        if sys.byteorder != "little":
            arr.byteswap()
        samples = arr
        scale = 2_147_483_648.0
    else:
        return 0.0, 0.0
    n = 0
    acc = 0.0
    peak = 0
    for s in samples:
        a = abs(s)
        if a > peak:
            peak = a
        acc += s * s
        n += 1
    if not n:
        return 0.0, 0.0
    return math.sqrt(acc / n) / scale, peak / scale


def _channel_fragments(block: bytes, channels: int, width: int) -> list[bytes]:
    """Split an interleaved block into per-channel fragments."""
    if channels == 1:
        return [block]
    if width == 2:
        arr = array.array("h")
        arr.frombytes(block[: len(block) // 2 * 2])
        if sys.byteorder != "little":
            arr.byteswap()
        per = len(arr) // channels
        return [arr[c::channels].tobytes() for c in range(channels)]
    # Generic path: deinterleave byte-wise for other widths.
    frame_bytes = width * channels
    out: list[bytearray] = [bytearray() for _ in range(channels)]
    for off in range(0, len(block) - frame_bytes + 1, frame_bytes):
        for c in range(channels):
            start = off + c * width
            out[c].extend(block[start : start + width])
    return [bytes(b) for b in out]


def iter_block_sets(
    path: str, block_s: float = 0.02, max_blocks: int | None = None
) -> Iterator[BlockSet]:
    """Yield :class:`BlockSet` for every block of a (possibly multi-channel) WAV."""
    with wave.open(path, "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        total_frames = wf.getnframes()
        block_frames = max(1, int(round(block_s * rate)))
        index = 0
        emitted = 0
        while True:
            if max_blocks is not None and emitted >= max_blocks:
                break
            frames = wf.readframes(block_frames)
            if not frames:
                break
            n_frames = len(frames) // (width * channels)
            t = index / rate
            fragments = _channel_fragments(frames, channels, width)
            ch_blocks: list[ChannelBlock] = []
            for frag in fragments:
                rms, peak = rms_peak(frag, width)
                ch_blocks.append(ChannelBlock(t=t, rms=rms, peak=peak))
            yield BlockSet(t=t, channels=tuple(ch_blocks))
            index += n_frames
            emitted += 1
            if n_frames < block_frames:
                break
        # Silence any trailing partial frame accounting is naturally covered.
        _ = total_frames


def iter_mono_blocks(
    path: str, block_s: float = 0.02, channel: int = 0
) -> Iterator[ChannelBlock]:
    """Yield per-block energy for one channel of a WAV (default channel 0)."""
    for bs in iter_block_sets(path, block_s=block_s):
        if channel < len(bs.channels):
            yield bs.channels[channel]


def read_window_pcm(
    path: str, start_s: float, end_s: float, channel: int | None = None
) -> tuple[bytes, int, int]:
    """Read a time window and return ``(little-endian int16 PCM, rate, channels)``.

    When ``channel`` is given the returned PCM is that channel as mono;
    otherwise the window keeps the file's channel layout (normalized to 16-bit).
    """
    with wave.open(path, "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        total = wf.getnframes()
        start_frame = max(0, min(total, int(round(start_s * rate))))
        end_frame = max(start_frame, min(total, int(round(end_s * rate))))
        wf.setpos(start_frame)
        raw = wf.readframes(end_frame - start_frame)
    if channel is not None and channels > 1:
        fragments = _channel_fragments(raw, channels, width)
        if channel >= len(fragments):
            channel = 0
        mono16 = _signed16_bytes(fragments[channel], width)
        return mono16, rate, 1
    pcm16 = _signed16_bytes(raw, width)
    return pcm16, rate, channels


def write_wav(path: str, pcm16: bytes, rate: int, channels: int = 1) -> str:
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm16)
    return path


def extract_window(
    path: str,
    start_s: float,
    end_s: float,
    out_path: str,
    channel: int | None = None,
) -> str:
    """Cut an audition clip (before/after an anomaly) to ``out_path``."""
    pcm, rate, ch = read_window_pcm(path, start_s, end_s, channel=channel)
    return write_wav(out_path, pcm, rate, ch)


def extract_window_bytes(
    path: str, start_s: float, end_s: float, channel: int | None = None
) -> bytes:
    """Same as :func:`extract_window` but return the encoded WAV bytes."""
    pcm, rate, ch = read_window_pcm(path, start_s, end_s, channel=channel)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def refine_dead_onset(
    path: str,
    approx_t: float,
    channel: int | None,
    dead_peak: float = 0.0015,
    search_s: float = 0.08,
    hold_frames: int = 240,
) -> float:
    """Refine a coarse dead-run onset to sample accuracy.

    Scans ``[approx_t-search_s, approx_t+search_s]`` for the first sample from
    which the signal stays at/below ``dead_peak`` for ``hold_frames`` (~5 ms at
    48 kHz).  Returns the refined time in seconds (falls back to approx_t).
    """
    try:
        info = wav_info(path)
        rate = info.framerate
        ch = channel if channel is not None else 0
        start = max(0.0, approx_t - search_s)
        end = approx_t + search_s
        pcm, _, out_ch = read_window_pcm(path, start, end, channel=ch if info.channels > 1 else None)
        # read_window_pcm returns mono int16 when a channel was selected.
        arr = array.array("h")
        arr.frombytes(pcm[: len(pcm) // 2 * 2])
        if sys.byteorder != "little":
            arr.byteswap()
        threshold = int(dead_peak * 32768)
        n = len(arr)
        i = 0
        while i + hold_frames < n:
            if abs(arr[i]) <= threshold:
                if all(abs(arr[j]) <= threshold for j in range(i, min(i + hold_frames, n))):
                    return start + i / rate
            i += 1
    except Exception:
        pass
    return approx_t


def write_silence_wav(path: str, duration_s: float, rate: int = 48000, channels: int = 1) -> str:
    frames = int(round(duration_s * rate))
    return write_wav(path, b"\x00\x00" * frames * channels, rate, channels)
