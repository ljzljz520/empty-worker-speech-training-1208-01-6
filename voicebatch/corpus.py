"""Ordered voice corpus.

A single fixed ordering of utterances is generated once as WAV files on disk.
Every seat, every remainder run, and the reference trainer load this same
ordered corpus, so differences in results can only come from how the trailing
remainder is handled.
"""

from __future__ import annotations

import math
import os
import wave
from dataclasses import dataclass

from . import BATCH_SIZE, N_CLASSES, N_FEATURES, N_MASTER_UTTERANCES

SAMPLE_RATE = 8000
SAMPLES_PER_UTT = 800  # 0.1 s


@dataclass(frozen=True)
class Utterance:
    index: int
    label: int
    wav_path: str
    features: tuple[float, ...]


def _signal(i: int) -> list[float]:
    """Deterministic synthetic 'voice' signal for utterance ``i``."""
    label = i % N_CLASSES
    base = 180.0 + 55.0 * label
    phase = (i * 0.37) % (2.0 * math.pi)
    out = []
    for n in range(SAMPLES_PER_UTT):
        t = n / SAMPLE_RATE
        env = math.sin(math.pi * n / SAMPLES_PER_UTT)
        val = 0.6 * math.sin(2.0 * math.pi * base * t + phase)
        val += 0.25 * math.sin(2.0 * math.pi * (base * 1.5) * t + phase * 2.0)
        # Deterministic low-amplitude jitter keeps features from degenerating.
        val += 0.03 * math.sin(2.0 * math.pi * (11.0 + (i % 5)) * t)
        out.append(env * val)
    return out


def _write_wav(path: str, samples: list[float]) -> None:
    frame = bytearray()
    for s in samples:
        pcm = int(max(-1.0, min(1.0, s)) * 32767)
        frame += int(pcm).to_bytes(2, byteorder="little", signed=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(bytes(frame))


def _features(samples: list[float]) -> tuple[float, ...]:
    n = len(samples)
    mean = sum(samples) / n
    var = sum((s - mean) ** 2 for s in samples) / n
    rms = math.sqrt(var)
    zero_crossings = sum(
        1 for a, b in zip(samples, samples[1:]) if (a >= 0.0) != (b >= 0.0)
    ) / (n - 1)
    energy = sum(s * s for s in samples) / n
    return (mean, rms, zero_crossings, energy)


def _normalization_stats(features: list[tuple[float, ...]]):
    means = [0.0] * N_FEATURES
    for f in features:
        for k in range(N_FEATURES):
            means[k] += f[k]
    means = [m / len(features) for m in means]
    stds = [0.0] * N_FEATURES
    for f in features:
        for k in range(N_FEATURES):
            stds[k] += (f[k] - means[k]) ** 2
    stds = [math.sqrt(s / len(features)) or 1.0 for s in stds]
    return means, stds


def build_corpus(data_dir: str, force: bool = False) -> list[Utterance]:
    """Generate WAVs (once) and return the ordered corpus with normalized features."""
    os.makedirs(data_dir, exist_ok=True)
    raw = []
    paths = []
    for i in range(N_MASTER_UTTERANCES):
        path = os.path.join(data_dir, f"utt_{i:03d}.wav")
        paths.append(path)
        if force or not os.path.exists(path):
            _write_wav(path, _signal(i))
        with wave.open(path, "rb") as wf:
            n = wf.getnframes()
            raw_bytes = wf.readframes(n)
        samples = [
            int.from_bytes(raw_bytes[j : j + 2], "little", signed=True) / 32768.0
            for j in range(0, len(raw_bytes), 2)
        ]
        raw.append(_features(samples))

    means, stds = _normalization_stats(raw)
    corpus = []
    for i, f in enumerate(raw):
        norm = tuple((f[k] - means[k]) / stds[k] for k in range(N_FEATURES))
        corpus.append(
            Utterance(index=i, label=i % N_CLASSES, wav_path=paths[i], features=norm)
        )
    return corpus


def corpus_fingerprint(corpus: list[Utterance]) -> str:
    import hashlib

    h = hashlib.sha256()
    for u in corpus:
        h.update(str(u.index).encode())
        h.update(str(u.label).encode())
        h.update(repr(u.features).encode())
    return h.hexdigest()[:16]


def plan_batches(n_valid: int) -> list[int]:
    """Valid-utterance counts per batch for an ordered run of ``n_valid`` utts."""
    full, rem = divmod(n_valid, BATCH_SIZE)
    sizes = [BATCH_SIZE] * full
    if rem:
        sizes.append(rem)
    return sizes


def valid_count_for_remainder(remainder: int) -> int:
    """Largest count <= master size whose final batch has exactly ``remainder`` utts."""
    if not 1 <= remainder <= BATCH_SIZE - 1:
        raise ValueError("remainder must be in 1..7")
    n = N_MASTER_UTTERANCES
    # Walk down from the full corpus; order never changes, only the tail is cut.
    while n % BATCH_SIZE != remainder:
        n -= 1
    return n
