"""Runs the calibration protocol over any frame source (webcam or video) and returns a UserProfile."""
from __future__ import annotations

import time
from typing import Callable, Iterator

import cv2
import numpy as np

from . import features, lowlight
from .calibration import UserProfile, compute_profile


def collect_features(engine_mesh, frames: Iterator[np.ndarray], seconds: float,
                     on_frame: Callable[[np.ndarray, float, float], None] | None = None,
                     low_light: bool = True, clock: Callable[[], float] = time.time):
    """Collect (EAR, MAR) samples from frames for `seconds`. `engine_mesh` is a MediaPipe FaceMesh."""
    ears, mars = [], []
    t0 = clock()
    for frame in frames:
        el = clock() - t0
        if el >= seconds:
            break
        if low_light and lowlight.is_low_light(frame):
            frame = lowlight.enhance_frame(frame)
        h, w = frame.shape[:2]
        out = engine_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if out.multi_face_landmarks:
            pts = features.landmarks_to_px(out.multi_face_landmarks[0].landmark, w, h)
            ears.append(features.mean_ear(pts)[2])
            mars.append(features.mar(pts))
        if on_frame is not None:
            on_frame(frame, el, seconds)
    return np.array(ears), np.array(mars)


def calibrate(name: str, engine_mesh, open_frames: Iterator[np.ndarray], closed_frames: Iterator[np.ndarray] | None = None,
              open_seconds: float = 8.0, closed_seconds: float = 4.0, **kw) -> UserProfile:
    open_ears, open_mars = collect_features(engine_mesh, open_frames, open_seconds, **kw)
    if len(open_ears) < 10:
        raise RuntimeError("Calibration failed: face not detected for enough frames. Check lighting/position.")
    closed_ears = None
    if closed_frames is not None:
        closed_ears, _ = collect_features(engine_mesh, closed_frames, closed_seconds, **kw)
        if len(closed_ears) < 5:
            closed_ears = None
    return compute_profile(name, open_ears, open_mars, closed_ears)
