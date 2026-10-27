"""Paper figures (vector PDF) from results/*.json -> docs/overleaf/figures/

    python scripts/make_figures.py        # needs results/metrics.json, extra_metrics.json, fusion_ci.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

RES = ROOT / "results"
OUT = ROOT / "docs" / "overleaf" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
M = json.loads((RES / "metrics.json").read_text())["models"]
X = json.loads((RES / "extra_metrics.json").read_text())
FC = json.loads((RES / "fusion_ci.json").read_text())

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})
C = {"baseline": "#7f7f7f", "eyenet_nophoto": "#3b6ea5", "eyenet": "#e4572e"}
LAB = {"baseline": "Baseline (Kunalmandhan's CNN)", "eyenet_nophoto": "EyeNet, normal training",
       "eyenet": "EyeNet + low-light training"}
SUF = {"42": "", "1": "_s1", "2": "_s2"}


def box(ax, x, y, w, h, text, fc, fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="#444", lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.15)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#222"))


def fig_architecture():
    fig, ax = plt.subplots(figsize=(3.45, 3.35))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10.2); ax.axis("off")
    inp, vis, mod, log, out = "#dbe9f6", "#e3f1df", "#fde8cf", "#f3dcea", "#e6e1f5"
    box(ax, 0.1, 8.6, 2.8, 1.4, "Webcam\n(OpenCV)", inp)
    box(ax, 3.6, 8.6, 2.8, 1.4, "Low-light\nenhancement", vis)
    box(ax, 7.1, 8.6, 2.8, 1.4, "MediaPipe\nFace Mesh", vis)
    arrow(ax, (2.9, 9.3), (3.6, 9.3)); arrow(ax, (6.4, 9.3), (7.1, 9.3))
    box(ax, 0.1, 6.3, 2.8, 1.4, "Eye crops\n64x64 gray", vis)
    box(ax, 3.6, 6.3, 2.8, 1.4, "EAR\n(eye ratio)", vis)
    box(ax, 7.1, 6.3, 2.8, 1.4, "MAR\n(mouth ratio)", vis)
    arrow(ax, (8.5, 8.6), (8.5, 7.7)); arrow(ax, (7.6, 8.6), (5.0, 7.7)); arrow(ax, (7.3, 8.6), (1.5, 7.7))
    box(ax, 0.1, 4.2, 2.8, 1.4, "EyeNet CNN\nP(closed)", mod)
    box(ax, 3.6, 4.2, 2.8, 1.4, "EAR threshold\n(per user)", mod)
    box(ax, 7.1, 4.2, 2.8, 1.4, "MAR threshold", mod)
    for x in (1.5, 5.0, 8.5):
        arrow(ax, (x, 6.3), (x, 5.6))
    ax.add_patch(Rectangle((3.35, 3.95), 3.3, 2.0, fc="none", ec="#b8a64a", ls="--", lw=0.8))
    ax.text(5.0, 6.12, "set by 12 s calibration", ha="center", va="center", fontsize=5.6, color="#6b5f12", style="italic")
    box(ax, 0.1, 1.55, 4.1, 1.5, "Fusion\n0.5 CNN + 0.5 EAR", log)
    box(ax, 5.2, 1.55, 4.7, 1.5, "Yawn test\n(MAR > threshold, 1 s)", log)
    arrow(ax, (1.5, 4.2), (1.5, 3.05)); arrow(ax, (5.0, 4.2), (2.9, 3.05)); arrow(ax, (8.5, 4.2), (8.2, 3.05))
    box(ax, 0.1, -0.2, 6.0, 1.3, "Monitor: PERCLOS, micro-sleep, yawns", log, 6.2)
    box(ax, 6.7, -0.2, 3.2, 1.3, "Alarm +\ndashboard", out, 6.2)
    arrow(ax, (2.1, 1.55), (2.1, 1.1)); arrow(ax, (7.4, 1.55), (5.0, 1.1)); arrow(ax, (6.1, 0.45), (6.7, 0.45))
    fig.savefig(OUT / "architecture.pdf", bbox_inches="tight", pad_inches=0.03); plt.close(fig)


def fig_training():
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.8))
    for n in C:
        h = json.loads((RES / "history" / f"{n}.json").read_text())
        axes[0].plot(range(1, 16), h["val_loss"], color=C[n], lw=1.2, label=LAB[n].replace(" (Kunalmandhan's CNN)", ""))
        axes[1].plot(range(1, 16), [a * 100 for a in h["val_acc"]], color=C[n], lw=1.2)
    axes[0].set_title("Validation loss", fontsize=7.5); axes[1].set_title("Validation accuracy (%)", fontsize=7.5)
    axes[1].set_ylim(84, 100)
    for ax in axes:
        ax.set_xlabel("Epoch", fontsize=7); ax.grid(alpha=0.3, lw=0.4)
    axes[0].legend(fontsize=5.6, frameon=True)
    fig.tight_layout(pad=0.4); fig.savefig(OUT / "training.pdf"); plt.close(fig)


def fig_conditions():
    keys = [("no glasses", "No glasses"), ("glasses", "Glasses"), ("no reflections", "No reflections"),
            ("high reflections", "Strong reflections"), ("good lighting", "Good lighting"), ("bad lighting", "Poor lighting")]
    acc = {r["condition"]: r["accuracy"] * 100 for r in M["eyenet"]["per_condition"]}
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    vals = [acc[k] for k, _ in keys]
    cols = ["#59a14f", "#e15759", "#59a14f", "#e15759", "#59a14f", "#f0a030"]
    bars = ax.barh([l for _, l in keys], vals, color=cols, edgecolor="#333", lw=0.5)
    for b, v in zip(bars, vals):
        ax.text(v + 0.2, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=6.8)
    ax.set_xlim(85, 101); ax.invert_yaxis(); ax.set_xlabel("Test accuracy (%)"); ax.grid(axis="x", alpha=0.3, lw=0.4)
    fig.tight_layout(pad=0.4); fig.savefig(OUT / "conditions.pdf"); plt.close(fig)


def fig_lowlight():
    """Accuracy vs degradation level; mean +- std over training seeds. Left = same family as training augmentation."""
    kinds = [("in-family", "insample_lowlight", None), ("shot noise (unseen)", "alt_lowlight", "shot"),
             ("side lighting (unseen)", "alt_lowlight", "side")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.0), sharey=True)
    for ax, (title, key, kind) in zip(axes, kinds):
        for cfg in C:
            curves = []
            for s, suf in SUF.items():
                name = cfg + suf
                if name not in X[key]:
                    continue
                rows = X[key][name] if kind is None else X[key][name][kind]
                clean = X["seeds"][cfg][s]["accuracy"] * 100
                curves.append([clean] + [r["acc"] * 100 for r in rows])
            a = np.array(curves)
            lv = [0.0] + [r["level"] for r in (X[key][cfg] if kind is None else X[key][cfg][kind])]
            m, sd = a.mean(0), (a.std(0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1]))
            ax.plot(lv, m, "o-", ms=2.6, lw=1.2, color=C[cfg], label=LAB[cfg])
            ax.fill_between(lv, m - sd, m + sd, color=C[cfg], alpha=0.2, lw=0)
        ax.axhline(50, color="k", ls=":", lw=0.7)
        ax.set_title(title, fontsize=7.5); ax.set_xlabel("degradation level"); ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("Test accuracy (%)"); axes[0].set_ylim(45, 101)
    axes[0].legend(fontsize=5.8, loc="lower left", frameon=True)
    fig.tight_layout(pad=0.4); fig.savefig(OUT / "lowlight.pdf"); plt.close(fig)


def fig_fusion():
    names = ["CNN only", "EAR, generic thr", "EAR, personal thr", "CNN+EAR, generic thr", "CNN+EAR, personal thr"]
    labels = ["CNN\nonly", "EAR\ngeneric", "EAR\npersonal", "CNN+EAR\ngeneric", "CNN+EAR\npersonal"]
    cols = [C["eyenet_nophoto"], "#c9c9c9", "#59a14f", "#c9c9c9", C["eyenet"]]
    pts = np.array([FC["accuracy"][n]["point"] * 100 for n in names])
    lo = np.array([FC["accuracy"][n]["ci95"][0] * 100 for n in names])
    hi = np.array([FC["accuracy"][n]["ci95"][1] * 100 for n in names])
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    ax.bar(range(5), pts, color=cols, edgecolor="#333", lw=0.5, yerr=[pts - lo, hi - pts], capsize=2.5, error_kw=dict(lw=0.8))
    for i, v in enumerate(pts):
        ax.text(i, 61.3, f"{v:.1f}", ha="center", fontsize=6.6)
    ax.set_xticks(range(5), labels, fontsize=5.6); ax.set_ylim(60, 96); ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", alpha=0.3, lw=0.4)
    fig.tight_layout(pad=0.4); fig.savefig(OUT / "fusion.pdf"); plt.close(fig)


for f in (fig_architecture, fig_training, fig_conditions, fig_lowlight, fig_fusion):
    f()
print("wrote figures to", OUT)
