"""Personalised thresholds: a short calibration measures the user's own EAR / MAR range."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import config


@dataclass
class UserProfile:
    name: str = "default"
    ear_open: float = 0.30           # typical EAR with eyes open
    ear_closed: float | None = None  # typical EAR with eyes closed (optional phase)
    ear_threshold: float = config.DEFAULT_EAR_THRESHOLD
    mar_baseline: float = 0.15       # mouth at rest
    mar_threshold: float = config.DEFAULT_MAR_THRESHOLD
    calibrated: bool = False
    created: float = field(default_factory=time.time)

    def save(self, directory: Path = config.PROFILES_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}.json"
        path.write_text(json.dumps(asdict(self), indent=2))
        return path

    @classmethod
    def load(cls, name: str, directory: Path = config.PROFILES_DIR) -> "UserProfile":
        return cls(**json.loads((directory / f"{name}.json").read_text()))


def list_profiles(directory: Path = config.PROFILES_DIR) -> list[str]:
    return sorted(p.stem for p in directory.glob("*.json")) if directory.exists() else []


def robust_open_level(ears: np.ndarray) -> float:
    """Median EAR of open-eye frames, ignoring blinks (frames far below the bulk of the data)."""
    ears = np.asarray(ears, dtype=float)
    ears = ears[np.isfinite(ears)]
    if len(ears) == 0:
        raise ValueError("no samples")
    first = np.median(ears)
    kept = ears[ears > 0.75 * first]
    return float(np.median(kept))


def compute_profile(name: str, open_ears, open_mars, closed_ears=None,
                    ratio: float = 0.75, yawn_factor: float = 3.0) -> UserProfile:
    """Build a profile from calibration samples.

    * Open-eyes only:  threshold = ratio * median open EAR  (default 75 %).
    * Open + closed:   threshold sits 40 % of the way from the closed level to the open level, so a
      user with naturally narrow eyes (high open/closed overlap on a global threshold) still gets a
      usable decision boundary.
    * Yawn threshold: a multiple of the user's resting MAR, never below the generic default.
    """
    ear_open = robust_open_level(open_ears)
    ear_closed = None
    if closed_ears is not None and len(closed_ears) > 0:
        ear_closed = float(np.median(np.asarray(closed_ears, dtype=float)))
        thr = ear_closed + 0.4 * (ear_open - ear_closed)
    else:
        thr = ratio * ear_open
    mar_base = float(np.median(np.asarray(open_mars, dtype=float))) if len(open_mars) else 0.15
    mar_thr = float(max(config.DEFAULT_MAR_THRESHOLD * 0.8, yawn_factor * mar_base))
    return UserProfile(name=name, ear_open=ear_open, ear_closed=ear_closed, ear_threshold=float(thr),
                       mar_baseline=mar_base, mar_threshold=mar_thr, calibrated=True)
