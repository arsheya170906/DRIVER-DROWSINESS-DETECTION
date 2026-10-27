"""Draw the system architecture and the training pipeline diagrams (docs/*.png)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / "docs"
DOCS.mkdir(exist_ok=True)

PALETTE = {"input": "#dbe9f6", "vision": "#e3f1df", "model": "#fde8cf", "logic": "#f3dcea", "output": "#e6e1f5"}


def box(ax, x, y, w, h, text, kind, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=PALETTE[kind], ec="#555", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p, q, text=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#333"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12, text, ha="center", fontsize=7, color="#333")


def system_diagram():
    fig, ax = plt.subplots(figsize=(13.5, 6.4))
    ax.set_xlim(0, 13.5); ax.set_ylim(0, 6.4); ax.axis("off")
    ax.set_title("Driver Drowsiness Detection: real-time architecture", fontsize=13, weight="bold")
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((9.55, 1.25), 2.1, 3.05, fc="#fffbe6", ec="#b8a64a", ls="--", lw=1.2))
    ax.text(10.6, 4.12, "personalised via calibration profile\n(8 s eyes open + 4 s closed)", ha="center",
            va="top", fontsize=6.8, color="#6b5f12")

    box(ax, 0.2, 2.75, 1.6, 1.0, "Webcam /\nvideo file\n(OpenCV)", "input")
    box(ax, 2.3, 2.75, 1.9, 1.0, "Low-light check\nmean brightness < 70?\ngamma + CLAHE", "vision")
    box(ax, 4.7, 2.75, 1.9, 1.0, "MediaPipe\nFace Mesh\n(478 landmarks)", "vision")
    arrow(ax, (1.8, 3.25), (2.3, 3.25)); arrow(ax, (4.2, 3.25), (4.7, 3.25))

    box(ax, 7.2, 4.6, 1.9, 0.9, "Eye crops (L/R)\n64x64 gray\n(frame gamma+CLAHE if dark)", "vision")
    box(ax, 9.7, 4.6, 1.8, 0.9, "EyeNet CNN\nP(closed)", "model")
    box(ax, 7.2, 2.75, 1.9, 0.9, "EAR from 6 eye\nlandmarks", "vision")
    box(ax, 9.7, 2.75, 1.8, 0.9, "EAR threshold\nP(closed)", "model")
    box(ax, 7.2, 1.45, 1.9, 0.9, "MAR from inner-lip\nlandmarks", "vision")
    box(ax, 9.7, 1.45, 1.8, 0.9, "MAR threshold\nyawn test", "model")
    arrow(ax, (6.6, 3.6), (7.2, 5.05)); arrow(ax, (6.6, 3.2), (7.2, 3.2)); arrow(ax, (6.6, 2.9), (7.2, 1.9))
    arrow(ax, (9.1, 5.05), (9.7, 5.05)); arrow(ax, (9.1, 3.2), (9.7, 3.2)); arrow(ax, (9.1, 1.9), (9.7, 1.9))

    box(ax, 12.0, 3.4, 1.4, 1.5, "Decision\nfusion\nw·CNN +\n(1-w)·EAR", "logic", 8)
    arrow(ax, (11.5, 5.05), (12.0, 4.6)); arrow(ax, (11.5, 3.2), (12.0, 3.7))
    box(ax, 12.0, 1.1, 1.4, 1.7, "Drowsiness\nmonitor\nPERCLOS\nmicro-sleep\nblinks, yawns\nOK/WARN/ALERT", "logic", 7)
    arrow(ax, (12.7, 3.4), (12.7, 2.8)); arrow(ax, (11.5, 1.9), (12.0, 1.9))

    # outputs fed from a bus below everything
    ax.plot([12.7, 12.7], [1.1, 0.95], color="#333", lw=1.2)
    ax.plot([12.7, 1.0], [0.95, 0.95], color="#333", lw=1.2)
    for x in (1.0, 3.55, 6.1):
        arrow(ax, (x, 0.95), (x, 0.65))
    box(ax, 0.2, 0.0, 1.6, 0.65, "Audible alarm", "output")
    box(ax, 2.6, 0.0, 1.9, 0.65, "Streamlit dashboard\nlive alerts, charts", "output", 8)
    box(ax, 5.2, 0.0, 1.8, 0.65, "SQLite history\nsessions, events", "output", 8)
    fig.savefig(DOCS / "architecture.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def training_diagram():
    fig, ax = plt.subplots(figsize=(13, 2.8))
    ax.set_xlim(0, 13); ax.set_ylim(0, 2.8); ax.axis("off")
    ax.set_title("Training and evaluation pipeline", fontsize=12, weight="bold")
    steps = [("MRL Eye Dataset\n84,898 PNG\n37 subjects", "input"), ("Cache\n64x64 gray\nnpz + metadata", "vision"),
             ("Subject-level split\n25 train / 6 val / 6 test\nno person overlap", "logic"),
             ("GPU augmentation\ngeometric + exposure,\ngamma, blur, noise", "vision"),
             ("Train CNN\nAdamW + OneCycle\nbest val-loss ckpt", "model"),
             ("Evaluate on test\nsubjects, per-condition,\nlow-light sweep", "output")]
    x = 0.1
    for i, (t, k) in enumerate(steps):
        box(ax, x, 0.8, 1.85, 1.2, t, k, 8)
        if i:
            arrow(ax, (x - 0.25, 1.4), (x, 1.4))
        x += 2.15
    fig.savefig(DOCS / "training_pipeline.png", dpi=170, bbox_inches="tight"); plt.close(fig)


system_diagram()
training_diagram()
print("wrote", DOCS / "architecture.png", DOCS / "training_pipeline.png")
