"""Collect per-frame evidence (CNN P(closed), EAR, brightness) with ground-truth eye state, for the
CNN-only vs EAR-only vs CNN+EAR comparison (see scripts/eval_fusion.py).

Two sources:

1) Guided webcam protocol (your own face, ground truth by instruction; raw frames are NOT stored):
       python scripts/collect_fusion_data.py webcam --subject alice --condition normal
       python scripts/collect_fusion_data.py webcam --subject alice --condition dim     # lights dimmed

   Protocol: 15 s eyes OPEN (blink naturally) -> 8 s eyes CLOSED, repeated --rounds times (default 2).
   Hint: the same protocol is available inside the dashboard ("Record eval data" tab).

2) Folders of face images (any labelled open/closed face dataset):
       python scripts/collect_fusion_data.py images --open DIR --closed DIR --subject set1 --condition normal --limit 3000

Output: results/fusion_data/<subject>_<condition>.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from drowsy import camera, config, fusion_data  # noqa: E402
from drowsy.engine import DrowsinessEngine  # noqa: E402

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="src", required=True)
w = sub.add_parser("webcam")
w.add_argument("--camera", type=int, default=0)
w.add_argument("--rounds", type=int, default=2)
i = sub.add_parser("images")
i.add_argument("--open", required=True)
i.add_argument("--closed", required=True)
i.add_argument("--limit", type=int, default=3000)
for p in (w, i):
    p.add_argument("--subject", required=True)
    p.add_argument("--condition", default="normal")
    p.add_argument("--checkpoint", default=str(config.MODELS_DIR / "eyenet.pt"))
    p.add_argument("--no-enhance", action="store_true", help="disable low-light enhancement")
a = ap.parse_args()

engine = DrowsinessEngine(mode="fusion", checkpoint=a.checkpoint, low_light=not a.no_enhance, draw=False)
rows = []

if a.src == "webcam":
    cap, err = camera.open_camera(a.camera)
    if cap is None:
        sys.exit(err)

    def show(frame, text, remaining, recording):
        disp = frame.copy()
        color = (0, 255, 255) if recording else (200, 200, 200)
        cv2.putText(disp, f"{text}  {max(remaining, 0):.0f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        if recording:
            cv2.circle(disp, (disp.shape[1] - 25, 25), 8, (0, 0, 255), -1)
        cv2.imshow("collect (q to abort)", disp)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise KeyboardInterrupt

    print(f"Recording {fusion_data.total_seconds(a.rounds):.0f} s. Face the camera; follow the on-screen text.")
    try:
        rows = fusion_data.run_protocol(engine, cap, a.subject, a.condition, a.rounds, on_frame=show)
    except KeyboardInterrupt:
        sys.exit("aborted, nothing saved")
    finally:
        cap.release()
        cv2.destroyAllWindows()
else:
    for folder, label in ((a.open, 0), (a.closed, 1)):
        files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[: a.limit]
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            r = engine.process(img, 0.0)
            if r.face and r.p_cnn is not None:
                rows.append(dict(subject=a.subject, condition=a.condition, closed=label, ear=r.ear, p_cnn=r.p_cnn,
                                 brightness=r.brightness, enhanced=int(r.enhanced)))

engine.close()
if not rows:
    sys.exit("No frames with a detected face were recorded. Check lighting and camera framing.")
out = fusion_data.save_rows(rows, a.subject, a.condition)
print(f"wrote {out}: {fusion_data.summarize(rows)}")
