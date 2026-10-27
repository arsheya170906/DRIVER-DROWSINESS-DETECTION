"""Low-light handling: brightness estimation, adaptive frame enhancement, and test-time darkening."""
from __future__ import annotations

import cv2
import numpy as np

LOW_LIGHT_MEAN = 70.0       # mean gray level (0-255) below which a frame counts as "low light"
_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
_CLAHE_FRAME = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))


def mean_brightness(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return float(gray.mean())


def is_low_light(bgr: np.ndarray, threshold: float = LOW_LIGHT_MEAN) -> bool:
    return mean_brightness(bgr) < threshold


def _gamma_lut(gamma: float) -> np.ndarray:
    return (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)


def enhance_frame(bgr: np.ndarray, target_mean: float = 110.0) -> np.ndarray:
    """Adaptive gamma lift towards a target mean brightness, then CLAHE on the luminance channel.

    Applied before face detection so MediaPipe keeps tracking in dim cabins.
    """
    mean = max(mean_brightness(bgr), 1.0)
    gamma = float(np.clip(np.log(target_mean / 255.0) / np.log(mean / 255.0), 0.35, 1.0))
    out = cv2.LUT(bgr, _gamma_lut(gamma))
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _CLAHE_FRAME.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance_crop(gray: np.ndarray) -> np.ndarray:
    """CLAHE for a grayscale eye crop (uint8)."""
    return _CLAHE.apply(gray)


def darken_np(img: np.ndarray, level: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """NumPy twin of augment.darken for uint8 images (level 0 = unchanged, 1 = very dark)."""
    rng = rng or np.random.default_rng(0)
    x = img.astype(np.float32) / 255.0
    out = (1.0 - 0.9 * level) * x ** (1.0 + 0.8 * level)
    out = out + 0.03 * level * rng.standard_normal(out.shape).astype(np.float32)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def enhance_gray(gray: np.ndarray, target_mean: float = 110.0, clahe: bool = True) -> np.ndarray:
    """Adaptive gamma lift (+ optional CLAHE) for a single grayscale (uint8) image; used for offline evaluation."""
    mean = max(float(gray.mean()), 1.0)
    gamma = float(np.clip(np.log(target_mean / 255.0) / np.log(mean / 255.0), 0.35, 1.0))
    out = cv2.LUT(gray, _gamma_lut(gamma))
    return _CLAHE.apply(out) if clahe else out


def degrade_alt(img: np.ndarray, level: float, kind: str, rng: np.random.Generator | None = None) -> np.ndarray:
    """Low-light degradations that are deliberately *different* from the training augmentation
    (augment.photometric / darken), used to test generalisation rather than memorisation.

    kind="shot": photon-limited sensor. Intensity is linearised (gamma 2.2), the photon budget is cut by
        (1 - 0.95 level), Poisson shot noise plus Gaussian read noise are added, then re-encoded.
    kind="side": uneven illumination such as a side window or a dashboard shadow. A left-to-right
        illumination ramp (dark side down to (1 - 0.9 level) x) plus a global exposure drop, mild noise.
    """
    rng = rng or np.random.default_rng(0)
    x = img.astype(np.float32) / 255.0
    if kind == "shot":
        lin = x ** 2.2
        photons = 150.0 * (1.0 - 0.95 * level)          # photons at full scale
        noisy = rng.poisson(lin * photons).astype(np.float32) / max(photons, 1e-3)
        noisy = noisy + 0.01 * rng.standard_normal(x.shape).astype(np.float32)
        out = np.clip(noisy * (1.0 - 0.85 * level), 0, 1) ** (1 / 2.2)
    elif kind == "side":
        ramp = np.linspace(1.0, 1.0 - 0.9 * level, x.shape[1], dtype=np.float32)[None, :]
        out = x * ramp * (1.0 - 0.5 * level) + 0.01 * rng.standard_normal(x.shape).astype(np.float32)
    else:
        raise ValueError(kind)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)
