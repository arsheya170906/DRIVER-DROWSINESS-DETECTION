"""Decision fusion of the CNN (appearance) and EAR (geometry) eye-closure evidence."""
from __future__ import annotations

import numpy as np

MODES = ("cnn", "ear", "fusion")


def ear_closed_prob(ear: float, threshold: float, softness: float = 0.15) -> float:
    """Map EAR to P(closed) with a logistic centred on the (personalised) threshold.

    `softness` is the transition width relative to the threshold, so the same shape works for a
    user with EAR_open = 0.38 and one with 0.25.
    """
    scale = max(threshold * softness, 1e-3)
    return float(1.0 / (1.0 + np.exp(-(threshold - ear) / scale * 2.0)))


def fuse(p_cnn: float | None, p_ear: float | None, mode: str = "fusion", w_cnn: float = 0.5) -> float | None:
    """P(closed) for the chosen mode. Falls back to whichever signal is available."""
    if mode == "cnn":
        return p_cnn
    if mode == "ear":
        return p_ear
    if p_cnn is None:
        return p_ear
    if p_ear is None:
        return p_cnn
    return float(w_cnn * p_cnn + (1.0 - w_cnn) * p_ear)


def adaptive_cnn_weight(brightness: float, base: float = 0.5) -> float:
    """In very dark frames crops are noisy, but landmarks (after enhancement) stay stable, so lean on EAR."""
    return float(np.interp(brightness, [20, 70], [base * 0.5, base]))
