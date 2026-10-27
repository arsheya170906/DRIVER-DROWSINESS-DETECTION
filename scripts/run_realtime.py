"""Standalone OpenCV window: webcam (or video file) -> drowsiness detection.

    python scripts/run_realtime.py --calibrate --name alice      # 8 s eyes open + 4 s eyes closed
    python scripts/run_realtime.py --profile alice --mode fusion
    python scripts/run_realtime.py --video clip.mp4 --mode cnn

Keys: q = quit, c = recalibrate.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from drowsy import calibrate_runner, camera, config  # noqa: E402
from drowsy.alarm import Alarm  # noqa: E402
from drowsy.calibration import UserProfile  # noqa: E402
from drowsy.engine import DrowsinessEngine  # noqa: E402
from drowsy.history import History  # noqa: E402
from drowsy.monitor import ALERT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--camera", type=int, default=0)
ap.add_argument("--video", type=str, default=None)
ap.add_argument("--mode", choices=["cnn", "ear", "fusion"], default="fusion")
ap.add_argument("--profile", default="default")
ap.add_argument("--name", default="user", help="profile name to save when calibrating")
ap.add_argument("--calibrate", action="store_true")
ap.add_argument("--checkpoint", default=str(config.MODELS_DIR / "eyenet.pt"))
ap.add_argument("--no-lowlight", action="store_true")
ap.add_argument("--no-alarm", action="store_true")
a = ap.parse_args()

if a.video:
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open {a.video}")
else:
    cap, err = camera.open_camera(a.camera)
    if cap is None:
        sys.exit(err)


def frames():
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield f


def prompt(text):
    def cb(frame, el, total):
        img = frame.copy()
        cv2.putText(img, f"{text}  {total - el:.0f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Drowsiness Detection", img)
        cv2.waitKey(1)
    return cb


def run_calibration(engine, name):
    print("Calibration: look at the camera with eyes OPEN...")
    open_cb = prompt("Keep eyes OPEN, look at camera")
    ears, mars = calibrate_runner.collect_features(engine._mesh, frames(), 8.0, on_frame=open_cb)
    print("Now CLOSE your eyes...")
    time.sleep(1.0)
    closed_ears, _ = calibrate_runner.collect_features(engine._mesh, frames(), 4.0, on_frame=prompt("CLOSE your eyes"))
    from drowsy.calibration import compute_profile
    prof = compute_profile(name, ears, mars, closed_ears if len(closed_ears) > 5 else None)
    path = prof.save()
    print(f"Saved {path}: EAR open={prof.ear_open:.3f} threshold={prof.ear_threshold:.3f} "
          f"MAR rest={prof.mar_baseline:.3f} yawn threshold={prof.mar_threshold:.3f}")
    return prof


try:
    profile = UserProfile.load(a.profile)
except FileNotFoundError:
    profile = UserProfile()

engine = DrowsinessEngine(profile, a.mode, a.checkpoint, low_light=not a.no_lowlight)
if a.calibrate:
    engine.profile = run_calibration(engine, a.name)

hist, alarm = History(), Alarm(not a.no_alarm)
sid = hist.start_session(engine.profile.name, a.mode, a.video or f"camera{a.camera}")
last_log, last_state = 0.0, 0
t0 = time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = time.time() - t0
    r = engine.process(frame, t)
    for ev in r.status.events:
        hist.log_event(sid, time.time(), ev["type"], ev["value"])
    if r.status.state == ALERT:
        if last_state != ALERT:
            hist.log_event(sid, time.time(), "alert", r.status.fatigue_score, "; ".join(r.status.reasons))
        alarm.trigger()
    last_state = r.status.state
    if t - last_log >= 1.0:
        last_log = t
        hist.log_sample(sid, time.time(), r.ear, r.mar, r.p_closed, r.status.perclos,
                        r.status.fatigue_score, r.status.state, r.brightness)
    cv2.imshow("Drowsiness Detection", r.frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("c"):
        engine.profile = run_calibration(engine, a.name)

hist.end_session(sid)
cap.release()
engine.close()
cv2.destroyAllWindows()
