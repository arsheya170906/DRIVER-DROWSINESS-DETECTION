"""Audible alarm: generates a beep WAV (no bundled third-party audio) and plays it without blocking."""
from __future__ import annotations

import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

from . import config

ALARM_WAV = config.ROOT / "assets" / "alarm.wav"


def ensure_alarm_wav(path: Path = ALARM_WAV, seconds: float = 1.2, sr: int = 22050) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sr * seconds)) / sr
    tone = np.sin(2 * np.pi * 880 * t) * (np.sin(2 * np.pi * 4 * t) > 0)   # 880 Hz, 4 Hz on/off
    pcm = (tone * 0.6 * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


class Alarm:
    def __init__(self, enabled: bool = True, min_interval_s: float = 2.0):
        self.enabled = enabled
        self.min_interval_s = min_interval_s
        self._last = -1e9
        self._proc: subprocess.Popen | None = None
        self.wav = ensure_alarm_wav()

    def trigger(self) -> bool:
        now = time.time()
        if not self.enabled or now - self._last < self.min_interval_s:
            return False
        if self._proc is not None and self._proc.poll() is None:
            return False
        cmd = {"darwin": ["afplay", str(self.wav)],
               "linux": ["aplay", "-q", str(self.wav)]}.get(sys.platform)
        try:
            if sys.platform == "win32":
                import winsound
                winsound.PlaySound(str(self.wav), winsound.SND_ASYNC | winsound.SND_FILENAME)
            elif cmd:
                self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                return False
        except (OSError, ImportError):
            return False
        self._last = now
        return True
