"""Per-frame pipeline: low-light enhancement -> MediaPipe Face Mesh -> EAR/MAR + eye-crop CNN -> fusion."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from . import config, features, fusion, lowlight
from . import model as M
from .calibration import UserProfile
from .monitor import ALERT, OK, WARNING, DrowsinessMonitor, MonitorConfig, MonitorStatus

STATE_COLORS = {OK: (80, 200, 80), WARNING: (0, 200, 255), ALERT: (60, 60, 240)}   # BGR


@dataclass
class FrameResult:
    face: bool = False
    ear: float | None = None
    mar: float | None = None
    p_cnn: float | None = None        # CNN P(closed), mean of both eyes
    p_ear: float | None = None        # EAR-derived P(closed)
    p_closed: float | None = None     # fused P(closed) used by the monitor
    brightness: float = 0.0
    enhanced: bool = False
    status: MonitorStatus = field(default_factory=MonitorStatus)
    frame: np.ndarray | None = None   # annotated BGR frame
    latency_ms: float = 0.0


class DrowsinessEngine:
    def __init__(self, profile: UserProfile | None = None, mode: str = "fusion",
                 checkpoint: Path | str = config.MODELS_DIR / "eyenet.pt", low_light: bool = True,
                 monitor_cfg: MonitorConfig | None = None, w_cnn: float = 0.5,
                 adaptive_weight: bool = False, draw: bool = True, crop_clahe: bool = False):
        import mediapipe as mp

        self.profile = profile or UserProfile()
        self.mode = mode
        self.low_light = low_light
        self.w_cnn = w_cnn
        self.adaptive_weight = adaptive_weight
        self.draw = draw
        self.crop_clahe = crop_clahe   # off by default: hurts the photometrically-augmented model (see report)
        self.monitor = DrowsinessMonitor(monitor_cfg)
        self.net = None
        if mode in ("cnn", "fusion"):
            # CPU inference: two 64x64 crops per frame is far cheaper than a GPU round-trip.
            self.net = M.load_checkpoint(Path(checkpoint), "cpu")
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self._t0 = time.time()

    def close(self) -> None:
        self._mesh.close()

    # ------------------------------------------------------------------
    def _cnn_closed_prob(self, gray: np.ndarray, boxes) -> float | None:
        crops = []
        for x0, y0, x1, y1 in boxes:
            c = gray[y0:y1, x0:x1]
            if c.size == 0 or min(c.shape) < 4:
                continue
            c = cv2.resize(c, (config.IMG_SIZE, config.IMG_SIZE), interpolation=cv2.INTER_AREA)
            crops.append(lowlight.enhance_crop(c) if (self._enhanced and self.crop_clahe) else c)
        if not crops:
            return None
        x = torch.from_numpy(np.stack(crops)).float().unsqueeze(1) / 255.0
        with torch.no_grad():
            p_open = torch.softmax(self.net(x), 1)[:, 1]
        return float(1.0 - p_open.mean())

    def process(self, frame_bgr: np.ndarray, t: float | None = None) -> FrameResult:
        t0 = time.perf_counter()
        t = (time.time() - self._t0) if t is None else t
        res = FrameResult()
        res.brightness = lowlight.mean_brightness(frame_bgr)
        self._enhanced = self.low_light and res.brightness < lowlight.LOW_LIGHT_MEAN
        work = lowlight.enhance_frame(frame_bgr) if self._enhanced else frame_bgr
        res.enhanced = self._enhanced

        h, w = work.shape[:2]
        out = self._mesh.process(cv2.cvtColor(work, cv2.COLOR_BGR2RGB))
        mouth_open = False
        if out.multi_face_landmarks:
            pts = features.landmarks_to_px(out.multi_face_landmarks[0].landmark, w, h)
            res.face = True
            _, _, res.ear = features.mean_ear(pts)
            res.mar = features.mar(pts)
            mouth_open = res.mar > self.profile.mar_threshold
            res.p_ear = fusion.ear_closed_prob(res.ear, self.profile.ear_threshold)
            boxes = [features.eye_box(pts, features.LEFT_EYE_CONTOUR, work.shape),
                     features.eye_box(pts, features.RIGHT_EYE_CONTOUR, work.shape)]
            if self.net is not None:
                gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
                res.p_cnn = self._cnn_closed_prob(gray, boxes)
            wc = fusion.adaptive_cnn_weight(res.brightness, self.w_cnn) if self.adaptive_weight else self.w_cnn
            res.p_closed = fusion.fuse(res.p_cnn, res.p_ear, self.mode, wc)

        res.status = self.monitor.update(t, res.p_closed, mouth_open, res.face)
        res.latency_ms = (time.perf_counter() - t0) * 1000
        res.frame = self._annotate(frame_bgr, res, locals().get("boxes")) if self.draw else frame_bgr
        return res

    # ------------------------------------------------------------------
    def _annotate(self, frame, res: FrameResult, boxes) -> np.ndarray:
        img = frame.copy()
        col = STATE_COLORS[res.status.state]
        if boxes and res.face:
            # boxes were computed on the (possibly enhanced) frame of identical size
            for x0, y0, x1, y1 in boxes:
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255) if res.status.eyes_closed else (80, 220, 80), 2)
        h = img.shape[0]
        cv2.rectangle(img, (0, h - 56), (img.shape[1], h), (0, 0, 0), -1)
        txt = res.status.state_name if res.face else "NO FACE"
        cv2.putText(img, txt, (10, h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
        info = (f"EAR {res.ear:.2f}  MAR {res.mar:.2f}  PERCLOS {res.status.perclos:.0%}"
                if res.face else "")
        cv2.putText(img, info, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        if res.enhanced:
            cv2.putText(img, "LOW-LIGHT MODE", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)
        if res.status.state == ALERT:
            cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), col, 8)
        return img
