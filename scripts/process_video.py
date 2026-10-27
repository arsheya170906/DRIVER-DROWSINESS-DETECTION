"""Headless processing of a video file: writes an annotated video and a per-second CSV, logs events.

    python scripts/process_video.py clip.mp4 --mode fusion --profile me --out results/demo.mp4
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from drowsy import config  # noqa: E402
from drowsy.calibration import UserProfile  # noqa: E402
from drowsy.engine import DrowsinessEngine  # noqa: E402
from drowsy.history import History  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--mode", choices=["cnn", "ear", "fusion"], default="fusion")
ap.add_argument("--profile", default="default")
ap.add_argument("--checkpoint", default=str(config.MODELS_DIR / "eyenet.pt"))
ap.add_argument("--out", default=None, help="annotated output video (mp4)")
ap.add_argument("--no-lowlight", action="store_true")
ap.add_argument("--no-history", action="store_true")
a = ap.parse_args()

try:
    profile = UserProfile.load(a.profile)
except FileNotFoundError:
    profile = UserProfile()
cap = cv2.VideoCapture(a.video)
if not cap.isOpened():
    sys.exit(f"Cannot open {a.video}")
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
engine = DrowsinessEngine(profile, a.mode, a.checkpoint, low_light=not a.no_lowlight)
hist = None if a.no_history else History()
sid = hist.start_session(profile.name, a.mode, Path(a.video).name) if hist else None
writer = None
rows, events, last_state, n = [], [], 0, 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = n / fps
    n += 1
    r = engine.process(frame, t)
    if a.out:
        if writer is None:
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
        writer.write(r.frame)
    for ev in r.status.events:
        events.append((round(t, 2), ev["type"], round(ev["value"], 2)))
        if hist:
            hist.log_event(sid, 0.0 + t, ev["type"], ev["value"])
    if r.status.state == 2 and last_state != 2:
        events.append((round(t, 2), "alert", "; ".join(r.status.reasons)))
        if hist:
            hist.log_event(sid, t, "alert", r.status.fatigue_score, "; ".join(r.status.reasons))
    last_state = r.status.state
    rows.append(dict(t=round(t, 3), face=int(r.face), ear=r.ear, mar=r.mar, p_cnn=r.p_cnn, p_ear=r.p_ear,
                     p_closed=r.p_closed, perclos=r.status.perclos, state=r.status.state, brightness=r.brightness))
if writer:
    writer.release()
if hist:
    hist.end_session(sid)
cap.release()
engine.close()
csv_path = Path(a.out).with_suffix(".csv") if a.out else None
if csv_path:
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
print(f"{n} frames @ {fps:.1f} fps, face found in {sum(r['face'] for r in rows)} frames")
for e in events:
    print("  event", e)
