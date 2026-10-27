"""Geometric facial features from MediaPipe Face Mesh landmarks: EAR (eyes) and MAR (mouth)."""
from __future__ import annotations

import numpy as np

# Six landmarks per eye in the order p1..p6 of Soukupova & Cech (2016):
# p1/p4 = horizontal corners, (p2,p6) and (p3,p5) = vertical pairs.
RIGHT_EYE_EAR = (33, 160, 158, 133, 153, 144)
LEFT_EYE_EAR = (362, 385, 387, 263, 373, 380)

# Full eye contours (used for cropping the eye region for the CNN)
RIGHT_EYE_CONTOUR = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
LEFT_EYE_CONTOUR = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)

# Mouth: inner-lip corners and three upper/lower inner-lip pairs
MOUTH_CORNERS = (78, 308)
MOUTH_PAIRS = ((81, 178), (13, 14), (311, 402))


def landmarks_to_px(landmarks, width: int, height: int) -> np.ndarray:
    """MediaPipe landmark list -> (N, 2) float pixel coordinates (aspect-ratio correct)."""
    return np.array([(lm.x * width, lm.y * height) for lm in landmarks], dtype=np.float64)


def ear(pts: np.ndarray, idx: tuple[int, ...]) -> float:
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    horiz = np.linalg.norm(p1 - p4)
    if horiz < 1e-6:
        return 0.0
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * horiz))


def mean_ear(pts: np.ndarray) -> tuple[float, float, float]:
    """Returns (left, right, mean) EAR."""
    left, right = ear(pts, LEFT_EYE_EAR), ear(pts, RIGHT_EYE_EAR)
    return left, right, (left + right) / 2.0


def mar(pts: np.ndarray) -> float:
    """Mouth aspect ratio: mean inner-lip opening / mouth width. A yawn gives a large, sustained MAR."""
    width = np.linalg.norm(pts[MOUTH_CORNERS[0]] - pts[MOUTH_CORNERS[1]])
    if width < 1e-6:
        return 0.0
    opening = np.mean([np.linalg.norm(pts[a] - pts[b]) for a, b in MOUTH_PAIRS])
    return float(opening / width)


def eye_box(pts: np.ndarray, contour: tuple[int, ...], frame_shape, pad_x=0.35, pad_y=0.6):
    """Square-ish padded crop box (x0, y0, x1, y1) around an eye, clipped to the frame."""
    h, w = frame_shape[:2]
    c = pts[list(contour)]
    x0, y0 = c.min(0)
    x1, y1 = c.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max((x1 - x0) * (1 + 2 * pad_x), (y1 - y0) * (1 + 2 * pad_y))
    x0, x1 = int(max(0, cx - side / 2)), int(min(w, cx + side / 2))
    y0, y1 = int(max(0, cy - side / 2)), int(min(h, cy + side / 2))
    return x0, y0, x1, y1
