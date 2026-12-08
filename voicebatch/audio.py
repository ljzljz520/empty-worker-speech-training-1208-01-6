"""WAV playback with stdlib-only fallback for headless/container environments."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import wave

_BACKENDS = (
    ("aplay", ["aplay", "-q"]),
    ("paplay", ["paplay"]),
    ("ffplay", ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]),
    ("play", ["play", "-q"]),
    ("afplay", ["afplay"]),
)


def wav_info(path: str) -> dict:
    with wave.open(path, "rb") as wf:
        return {
            "channels": wf.getnchannels(),
            "sample_width": wf.getsampwidth(),
            "framerate": wf.getframerate(),
            "frames": wf.getnframes(),
            "duration": wf.getnframes() / wf.getframerate(),
        }


def is_playable(path: str) -> bool:
    """A WAV is playable here if it parses and (in headless mode) the stdlib
    fallback can decode its frames."""
    try:
        with wave.open(path, "rb") as wf:
            return wf.getnframes() > 0 and wf.readframes(wf.getnframes()) != b""
    except (wave.Error, OSError, EOFError):
        return False


def play(path: str, simulated: bool | None = None, timeout: float = 10.0) -> str:
    """Play a WAV. Returns the backend actually used.

    On machines without an audio device (CI/container), ``simulated`` playback
    decodes the whole file through :mod:`wave` so callers still get a hard
    failure if the recording is corrupt or missing.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    # Always parse first: a broken recording must fail even in simulated mode.
    info = wav_info(path)

    if simulated is None:
        simulated = not any(shutil.which(b) for b, _ in _BACKENDS)

    if not simulated:
        for binary, prefix in _BACKENDS:
            if shutil.which(binary):
                subprocess.run(prefix + [path], check=True, timeout=timeout)
                return binary

    # Stdlib fallback: full decode plus a short real-time tail so the call is
    # observably asynchronous-safe and the frames are touched.
    with wave.open(path, "rb") as wf:
        wf.readframes(wf.getnframes())
    time.sleep(min(info["duration"], 0.05))
    return "stdlib-simulated"
