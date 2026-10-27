"""Camera helpers: robust opening (macOS AVFoundation, warm-up) and actionable error messages."""
from __future__ import annotations

import sys

import cv2

PERMISSION_HINT = {
    "darwin": ("Camera not available. macOS: System Settings → Privacy & Security → Camera → enable the app you "
               "launched this from (Terminal / iTerm / VS Code), then restart that app and run the command again. "
               "Also close Zoom/FaceTime/other apps that may be using the camera."),
    "win32": ("Camera not available. Windows: Settings → Privacy & security → Camera → allow desktop apps, "
              "and close other apps that use the camera."),
}.get(sys.platform, "Camera not available. Check that a webcam is connected, you can access /dev/video*, "
                    "and no other program is using it.")


def open_camera(index: int = 0, width: int = 640, height: int = 480, warmup: int = 5):
    """Returns (cap, None) on success or (None, error_message). Reads a few frames so exposure settles."""
    cap = cv2.VideoCapture(int(index), cv2.CAP_AVFOUNDATION) if sys.platform == "darwin" else cv2.VideoCapture(int(index))
    if not cap.isOpened():
        cap.release()
        return None, f"Cannot open camera index {index}. {PERMISSION_HINT}"
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    ok = False
    for _ in range(max(1, warmup)):
        ok, _frame = cap.read()
    if not ok:
        cap.release()
        return None, f"Camera {index} opened but returned no frames. {PERMISSION_HINT}"
    return cap, None


def list_cameras(max_index: int = 4) -> list[int]:
    found = []
    for i in range(max_index):
        cap, _ = open_camera(i, warmup=1)
        if cap is not None:
            found.append(i)
            cap.release()
    return found
