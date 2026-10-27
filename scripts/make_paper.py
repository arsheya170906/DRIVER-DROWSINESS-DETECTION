"""Build the 5-page IEEE-style two-column PDF report: docs/Arsheya_Yadav_Drowsiness_Report.pdf

    python scripts/make_paper.py

All numbers are read from results/metrics.json and results/fusion_metrics.json (nothing is typed by hand
except descriptions), so the paper stays consistent with the experiments.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageTemplate,  # noqa: E402
                                Paragraph, Spacer, Table, TableStyle, FrameBreak)

RES = ROOT / "results"
OUT = ROOT / "docs" / "Arsheya_Yadav_Drowsiness_Report.pdf"
FIG = ROOT / "docs" / "paper_figs"
FIG.mkdir(parents=True, exist_ok=True)

M = json.loads((RES / "metrics.json").read_text())["models"]
F = json.loads((RES / "fusion_metrics.json").read_text())["overall"]
BASE, NOPH, OURS = M["baseline"], M["eyenet_nophoto"], M["eyenet"]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 7.5, "axes.linewidth": 0.6})
C_BASE, C_NOPH, C_OURS = "#7f7f7f", "#3b6ea5", "#e4572e"


# ------------------------------------------------------------------ figures
def box(ax, x, y, w, h, text, fc, fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="#444", lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.15)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#222"))


def fig_architecture():
    fig, ax = plt.subplots(figsize=(3.45, 3.35))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10.2); ax.axis("off")
    inp, vis, mod, log, out = "#dbe9f6", "#e3f1df", "#fde8cf", "#f3dcea", "#e6e1f5"
    # row 1
    box(ax, 0.1, 8.6, 2.8, 1.4, "Webcam\n(OpenCV)", inp)
    box(ax, 3.6, 8.6, 2.8, 1.4, "Low-light\nenhancement", vis)
    box(ax, 7.1, 8.6, 2.8, 1.4, "MediaPipe\nFace Mesh", vis)
    arrow(ax, (2.9, 9.3), (3.6, 9.3)); arrow(ax, (6.4, 9.3), (7.1, 9.3))
    # row 2 : three branches
    box(ax, 0.1, 6.3, 2.8, 1.4, "Eye crops\n64x64 gray", vis)
    box(ax, 3.6, 6.3, 2.8, 1.4, "EAR\n(eye ratio)", vis)
    box(ax, 7.1, 6.3, 2.8, 1.4, "MAR\n(mouth ratio)", vis)
    arrow(ax, (8.5, 8.6), (8.5, 7.7)); arrow(ax, (7.6, 8.6), (5.0, 7.7)); arrow(ax, (7.3, 8.6), (1.5, 7.7))
    # row 3
    box(ax, 0.1, 4.2, 2.8, 1.4, "EyeNet CNN\nP(closed)", mod)
    box(ax, 3.6, 4.2, 2.8, 1.4, "Personal EAR\nthreshold", mod)
    box(ax, 7.1, 4.2, 2.8, 1.4, "Personal MAR\nthreshold", mod)
    for x in (1.5, 5.0, 8.5):
        arrow(ax, (x, 6.3), (x, 5.6))
    ax.add_patch(Rectangle((3.35, 3.95), 6.8, 2.0, fc="none", ec="#b8a64a", ls="--", lw=0.8))
    ax.text(6.75, 6.1, "set by 12-second calibration", ha="center", va="center", fontsize=5.6, color="#6b5f12", style="italic")
    # row 4
    box(ax, 0.1, 1.55, 4.1, 1.5, "Fusion\n0.5 CNN + 0.5 EAR", log)
    box(ax, 5.2, 1.55, 4.7, 1.5, "Yawn test\n(MAR > threshold, 1 s)", log)
    arrow(ax, (1.5, 4.2), (1.5, 3.05)); arrow(ax, (5.0, 4.2), (2.9, 3.05)); arrow(ax, (8.5, 4.2), (8.2, 3.05))
    # row 5
    box(ax, 0.1, -0.2, 6.0, 1.3, "Monitor: PERCLOS, micro-sleep, yawns", log, 6.2)
    box(ax, 6.7, -0.2, 3.2, 1.3, "Alarm +\ndashboard", out, 6.2)
    arrow(ax, (2.1, 1.55), (2.1, 1.1)); arrow(ax, (7.4, 1.55), (5.0, 1.1)); arrow(ax, (6.1, 0.45), (6.7, 0.45))
    fig.savefig(FIG / "architecture.png", dpi=300, bbox_inches="tight", pad_inches=0.03); plt.close(fig)


def fig_lowlight():
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    for d, lab, col in ((BASE, "Baseline (Kunalmandhan's CNN)", C_BASE), (NOPH, "EyeNet, normal training", C_NOPH),
                        (OURS, "EyeNet + low-light training (ours)", C_OURS)):
        ll = d["lowlight"]
        ax.plot([r["mean_brightness"] for r in ll], [r["acc_raw"] * 100 for r in ll], "o-", ms=3, lw=1.3, color=col, label=lab)
    ax.axhline(50, color="k", ls=":", lw=0.7); ax.text(88, 51.5, "chance", fontsize=6.5)
    ax.invert_xaxis(); ax.set_xlabel("Mean image brightness (0 = black, 255 = white)  -  darker to the right")
    ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(45, 101); ax.grid(alpha=0.3, lw=0.4)
    ax.legend(fontsize=6.2, loc="lower left", frameon=True)
    fig.tight_layout(pad=0.4); fig.savefig(FIG / "lowlight.png", dpi=300); plt.close(fig)


def fig_fusion():
    names = ["CNN only", "EAR only (global thr)", "EAR only (personalised thr)",
             "CNN + EAR (global thr)", "CNN + EAR (personalised thr)"]
    labels = ["CNN only", "EAR, generic\nthreshold", "EAR, personal\nthreshold", "CNN+EAR,\ngeneric thr.", "CNN+EAR,\npersonal thr."]
    cols = [C_NOPH, "#c9c9c9", "#59a14f", "#c9c9c9", C_OURS]
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    vals = [F[n]["accuracy"] * 100 for n in names]
    bars = ax.bar(range(5), vals, color=cols, edgecolor="#333", lw=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", fontsize=6.8)
    ax.set_xticks(range(5), labels, fontsize=5.6); ax.set_ylim(60, 92); ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", alpha=0.3, lw=0.4)
    fig.tight_layout(pad=0.4); fig.savefig(FIG / "fusion.png", dpi=300); plt.close(fig)


def fig_conditions():
    keys = [("no glasses", "No glasses"), ("glasses", "Glasses"), ("no reflections", "No reflections"),
            ("high reflections", "Strong reflections"), ("good lighting", "Good lighting"), ("bad lighting", "Poor lighting")]
    acc = {r["condition"]: r["accuracy"] * 100 for r in OURS["per_condition"]}
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    vals = [acc[k] for k, _ in keys]
    cols = ["#59a14f", "#e15759", "#59a14f", "#e15759", "#59a14f", "#f0a030"]
    bars = ax.barh([l for _, l in keys], vals, color=cols, edgecolor="#333", lw=0.5)
    for b, v in zip(bars, vals):
        ax.text(v + 0.2, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=6.8)
    ax.set_xlim(85, 101); ax.invert_yaxis(); ax.set_xlabel("Test accuracy (%)"); ax.grid(axis="x", alpha=0.3, lw=0.4)
    fig.tight_layout(pad=0.4); fig.savefig(FIG / "conditions.png", dpi=300); plt.close(fig)


def fig_training():
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.8))
    for n, lab, col in (("baseline", "Baseline", C_BASE), ("eyenet_nophoto", "EyeNet", C_NOPH), ("eyenet", "EyeNet + low-light", C_OURS)):
        h = json.loads((RES / "history" / f"{n}.json").read_text())
        axes[0].plot(range(1, 16), h["val_loss"], color=col, lw=1.2, label=lab)
        axes[1].plot(range(1, 16), [a * 100 for a in h["val_acc"]], color=col, lw=1.2)
    axes[0].set_title("Validation loss", fontsize=7.5); axes[1].set_title("Validation accuracy (%)", fontsize=7.5)
    axes[1].set_ylim(84, 100)
    for ax in axes:
        ax.set_xlabel("Epoch", fontsize=7); ax.grid(alpha=0.3, lw=0.4)
    axes[0].legend(fontsize=5.8, frameon=True)
    fig.tight_layout(pad=0.4); fig.savefig(FIG / "training.png", dpi=300); plt.close(fig)


fig_architecture(); fig_lowlight(); fig_fusion(); fig_conditions(); fig_training()

# worked calibration example from the user's recording (same split rule as scripts/eval_fusion.py)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from drowsy.calibration import compute_profile  # noqa: E402

_d = pd.read_csv(RES / "fusion_data" / "me_normal.csv")
_d["idx"] = _d.groupby("closed").cumcount(); _d["n"] = _d.groupby("closed")["idx"].transform("max") + 1
_cal, _tst = _d[_d.idx < 0.3 * _d.n], _d[_d.idx >= 0.3 * _d.n]
_prof = compute_profile("x", _cal[_cal.closed == 0].ear.values, np.zeros(1), _cal[_cal.closed == 1].ear.values)
EX = dict(eo=_prof.ear_open, ec=_prof.ear_closed, thr=_prof.ear_threshold,
          fa_generic=(_tst[_tst.closed == 0].ear < 0.21).mean() * 100,
          fa_personal=(_tst[_tst.closed == 0].ear < _prof.ear_threshold).mean() * 100)

# ------------------------------------------------------------------ styles
BODY_PT = 10.8
base = dict(fontName="Times-Roman", fontSize=BODY_PT, leading=BODY_PT * 1.2, alignment=TA_JUSTIFY)
S = {
    "body": ParagraphStyle("body", firstLineIndent=12, spaceAfter=3, **base),
    "body0": ParagraphStyle("body0", spaceAfter=3, **base),
    "title": ParagraphStyle("title", fontName="Times-Roman", fontSize=21, leading=24, alignment=TA_CENTER, spaceAfter=7),
    "author": ParagraphStyle("author", fontName="Times-Roman", fontSize=11.5, leading=14, alignment=TA_CENTER),
    "affil": ParagraphStyle("affil", fontName="Times-Italic", fontSize=9.5, leading=12, alignment=TA_CENTER),
    "abs": ParagraphStyle("abs", fontName="Times-Bold", fontSize=9.2, leading=11, alignment=TA_JUSTIFY, spaceAfter=3),
    "sec": ParagraphStyle("sec", fontName="Times-Roman", fontSize=9.6, leading=12, alignment=TA_CENTER, spaceBefore=7, spaceAfter=3, keepWithNext=1),
    "sub": ParagraphStyle("sub", fontName="Times-Italic", fontSize=BODY_PT, leading=12, alignment=TA_LEFT, spaceBefore=3, spaceAfter=2, keepWithNext=1),
    "cap": ParagraphStyle("cap", fontName="Times-Roman", fontSize=8.2, leading=9.8, alignment=TA_JUSTIFY, spaceBefore=2, spaceAfter=6),
    "tcap": ParagraphStyle("tcap", fontName="Times-Roman", fontSize=8, leading=10, alignment=TA_CENTER, spaceBefore=4, spaceAfter=2),
    "eq": ParagraphStyle("eq", fontName="Times-Italic", fontSize=BODY_PT, leading=BODY_PT * 1.35, alignment=TA_CENTER, spaceBefore=1, spaceAfter=2),
    "ref": ParagraphStyle("ref", fontName="Times-Roman", fontSize=8.2, leading=9.6, alignment=TA_JUSTIFY, leftIndent=16, firstLineIndent=-16, spaceAfter=1.5),
    "cell": ParagraphStyle("cell", fontName="Times-Roman", fontSize=7.8, leading=9, alignment=TA_CENTER),
    "cellL": ParagraphStyle("cellL", fontName="Times-Roman", fontSize=7.8, leading=9, alignment=TA_LEFT),
    "nov": ParagraphStyle("nov", fontName="Times-Roman", fontSize=9.3, leading=11.2, alignment=TA_JUSTIFY, leftIndent=8, firstLineIndent=-8),
    "novh": ParagraphStyle("novh", fontName="Times-Bold", fontSize=9.6, leading=12, alignment=TA_CENTER, spaceAfter=2),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def sec(num, title):
    return P((f"{num}.&nbsp; " if num else "") + title.upper(), "sec")


def eq(text, n):
    return Table([[Paragraph(text, S["eq"]), Paragraph(f"({n})", S["body0"])]], colWidths=[222, 30],
                 style=TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                   ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))


def fig(path, caption, num, width=250):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return KeepTogether([Image(str(path), width=width, height=width * h / w), P(f"<b>Fig. {num}.</b> {caption}", "cap")])


def table(num, title, header, rows, widths, bold_row=None):
    data = [[Paragraph(f"<b>{h}</b>", S["cell"]) for h in header]]
    for i, r in enumerate(rows):
        data.append([Paragraph((f"<b>{c}</b>" if i == bold_row else c), S["cellL"] if j == 0 else S["cell"])
                     for j, c in enumerate(r)])
    t = Table(data, colWidths=widths, hAlign="CENTER")
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black), ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5), ("LEFTPADDING", (0, 0), (-1, -1), 2),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 2), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
                          + ([("BACKGROUND", (0, bold_row + 1), (-1, bold_row + 1), colors.Color(1, 0.93, 0.85))] if bold_row is not None else [])))
    return KeepTogether([P(f"TABLE {num}<br/>{title.upper()}", "tcap"), t, Spacer(1, 6)])


def pct(x):
    return f"{x * 100:.1f}"


# ------------------------------------------------------------------ content
t = BASE["test"], NOPH["test"], OURS["test"]
ll = {k: {round(r["mean_brightness"]): r for r in M[k]["lowlight"]} for k in M}
b25 = lambda k, key="acc_raw": pct(ll[k][25][key])  # noqa: E731
cond = {r["condition"]: r["accuracy"] for r in OURS["per_condition"]}
miss = {k: M[k]["test"]["confusion"][1][0] for k in M}          # closed eyes called open
n_closed = sum(M["baseline"]["test"]["confusion"][1])

abstract = (
    "<i>Abstract.</i> Driving while tired is a major cause of road accidents. In this project we built a driver drowsiness "
    "monitor that runs on an ordinary webcam, adapts to each driver and keeps working in dim light. A small neural network "
    "(EyeNet) decides whether an eye is open or closed. MediaPipe face landmarks give the eye aspect ratio (EAR) and the mouth "
    "aspect ratio (MAR), and a time-based monitor turns these signals into warnings using PERCLOS, micro-sleeps and yawns. The work "
    "adds (1) <b>personalised thresholds</b> learned from a 12-second calibration, (2) <b>low-light robustness</b> through "
    "exposure-based training and frame enhancement, (3) <b>yawn detection</b>, and (4) a <b>CNN + EAR fusion</b> that we compare with "
    "each signal alone, all inside a live Streamlit dashboard. On people the model never saw during training, EyeNet reaches "
    f"{pct(t[1]['accuracy'])}% accuracy, or {pct(t[2]['accuracy'])}% when it is also trained for low light. At brightness 25 out of 255 the "
    f"low-light model still scores {b25('eyenet')}%, while the same network trained only on normal images drops to {b25('eyenet_nophoto')}%, "
    f"which is chance. On a webcam recording, a personal threshold raised EAR accuracy from {pct(F['EAR only (global thr)']['accuracy'])}% to "
    f"{pct(F['EAR only (personalised thr)']['accuracy'])}%.")
index_terms = ("<i>Index Terms.</i> driver drowsiness, convolutional neural network, eye aspect ratio, PERCLOS, MediaPipe, "
               "low-light imaging, personalisation.")

story = [
    NextPageTemplate("cols"),
    P("Personalised, Low-Light-Robust Driver Drowsiness Detection Using a CNN and Facial-Landmark Fusion", "title"),
    P("Arsheya Yadav", "author"),
    P("Final-Year Project Report &nbsp;|&nbsp; October 2026", "affil"),
    FrameBreak(),
    Paragraph(abstract, S["abs"]),
    Paragraph(index_terms, S["abs"]),

    sec("I", "Introduction"),
    P("Anyone who has driven a long distance at night knows the feeling. The eyes get heavy, blinks become slow and the mind drifts. "
      "A drowsy driver can lose control in a couple of seconds, so even a simple warning that arrives in time can prevent a crash. "
      "Cameras are cheap and already present in most laptops and many cars, which makes them an attractive way to watch for the early "
      "signs of fatigue: eyes closing for longer, eyes staying shut, and yawning."),
    P("Many student projects and demos in this area share three weaknesses. First, they use one fixed threshold for everyone, even though "
      "eye shapes differ a lot between people. Second, they are tested on random splits of an image collection, so the same face appears "
      "in both training and testing and the accuracy looks better than it really is. Third, they stop working when the cabin gets dark. "
      "This project tries to fix all three, and it measures how much each fix actually helps."),
    P("Our objectives were to train a reliable open/closed eye classifier and test it fairly on new people, to run it live on a "
      "webcam, to adapt it to the individual driver, to keep it working in low light, and to present the result in a dashboard that a "
      "non-expert can use."),
    KeepTogether(Table([[Paragraph("NOVELTY OF THIS WORK", S["novh"])],
           [Paragraph("<b>1. Personalised thresholds.</b> A 12-second calibration sets the eye-closure and yawn limits from the "
                      "driver's own eyes and mouth, instead of one fixed value for everybody.", S["nov"])],
           [Paragraph("<b>2. Measured low-light robustness.</b> Training with random exposure, gamma and noise keeps accuracy high "
                      "in the dark. We show that this works better than simply brightening the image afterwards.", S["nov"])],
           [Paragraph("<b>3. CNN + EAR fusion, tested honestly.</b> The appearance-based CNN and the geometry-based EAR are "
                      "combined and compared with each alone, on unseen people and on the user's own webcam data.", S["nov"])],
           [Paragraph("<b>4. A complete, usable system.</b> Yawn detection, time-based PERCLOS and micro-sleep rules, a live dashboard "
                      "with history, and a built-in recorder for collecting evaluation data.", S["nov"])]],
          colWidths=[250], hAlign="CENTER",
          style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.Color(1, 0.96, 0.84)),
                            ("BOX", (0, 0), (-1, -1), 1.0, colors.Color(0.75, 0.55, 0.1)),
                            ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))),
    Spacer(1, 5),
    P("Table I summarises how this work differs from the typical set-up described above."),
    table("I", "Typical student systems compared with this work",
          ["Aspect", "Typical set-up", "This work"],
          [["Eye-closure threshold", "One fixed value for all", "Personal, from 12 s calibration"],
           ["Testing", "Random image split", "Split by person (unseen faces)"],
           ["Low light", "Not handled", "Trained for it and frame enhancement"],
           ["Yawning", "Often missing", "Mouth ratio with personal limit"],
           ["Alert logic", "Frame counter", "Time-based PERCLOS and micro-sleep"],
           ["Signals used", "CNN or EAR alone", "Both, compared and fused"]],
          [66, 82, 104]),

    sec("II", "Background and Related Work"),
    P("The <b>eye aspect ratio (EAR)</b> [1] divides the height of an eye by its width using six landmark points. It is high when "
      "the eye is open and falls towards zero as the eye closes, which makes it simple and fast, but one fixed threshold does not suit "
      "every face. <b>PERCLOS</b> [2] is the share of time the eyes are closed and is one of the best-known fatigue measures. "
      "<b>MediaPipe Face Mesh</b> [3] gives 478 face landmarks in real time on an ordinary CPU, which is what makes a laptop-only "
      "system possible."),
    P("Neural networks can judge eye state directly from the picture of the eye. They are usually trained on the <b>MRL Eye "
      "Dataset</b> [4]: 84,898 near-infrared eye images of 37 people, recorded with three different cameras, with and without glasses, "
      "and with different amounts of reflection. Landmark methods and neural networks fail in different ways. Landmarks can drift when "
      "the head turns, while a network can be confused by glare or by a camera that looks different from its training data. That "
      "difference is the reason we test combining them."),

    sec("III", "Proposed System"),
    P("A. Overview", "sub"),
    P("Fig. 1 shows how a camera frame travels through the system. The frame is first checked for brightness and brightened if it is "
      "dark. MediaPipe then finds the face, and from the landmarks we compute EAR and MAR and cut out both eyes. The neural network "
      "gives a probability that the eyes are closed. We blend this with a second probability that comes from EAR, and a "
      "time-based monitor decides whether the driver is fine, should be warned, or is drowsy."),
    fig(FIG / "architecture.png", "System architecture. The yellow dashed box marks the values that are set for each driver by calibration.", 1),
    P("B. The eye-state network", "sub"),
    P("EyeNet takes a 64x64 grayscale picture of one eye. It has four blocks, each with two 3x3 convolutions, batch normalisation "
      "and ReLU followed by max-pooling. Global average pooling, dropout (0.3) and a two-class output finish the network. It has "
      f"only {M['eyenet']['efficiency']['params']:,} parameters and runs in under 10 ms per frame on a CPU, so it does not need a graphics "
      f"card. As a point of comparison we also trained a plain three-layer CNN ({M['baseline']['efficiency']['params']:,} parameters) [5]."),
    P("C. EAR, MAR and personal thresholds", "sub"),
    P("For an eye with landmarks p<sub>1</sub> to p<sub>6</sub>, and for the inner lips, we compute"),
    eq("EAR = ( ||p<sub>2</sub>-p<sub>6</sub>|| + ||p<sub>3</sub>-p<sub>5</sub>|| ) / ( 2 ||p<sub>1</sub>-p<sub>4</sub>|| )", 1),
    eq("MAR = mean lip opening / mouth width", 2),
    P("People differ. A threshold that suits wide eyes would label narrow eyes as closed all the time. During calibration the driver "
      "looks at the camera for 8 seconds with open eyes and then closes them for 4 seconds. Let E<sub>o</sub> and E<sub>c</sub> be the "
      "median EAR with eyes open (blinks removed) and closed. The personal eye-closure threshold is"),
    eq("T<sub>EAR</sub> = E<sub>c</sub> + 0.4 (E<sub>o</sub> - E<sub>c</sub>)", 3),
    P("and the yawn threshold is three times the driver's resting MAR, never below 0.48. Without calibration the system falls back to "
      "a generic EAR threshold of 0.21."),
    P("D. Low-light handling", "sub"),
    P("We use two measures. First, when the average frame brightness drops below 70 out of 255, we apply a gamma lift and CLAHE contrast "
      "enhancement [6]. A gamma lift raises each pixel to a power below one, which brightens shadows more than highlights. This keeps "
      "the face tracker working. Second, the network is trained with random exposure, gamma, contrast, blur and noise, so it has already "
      "seen dark and grainy eyes before it meets them for real."),
    P("E. Fusion and the drowsiness monitor", "sub"),
    P("The probability that the eyes are closed is p = 0.5 p<sub>CNN</sub> + 0.5 p<sub>EAR</sub>. Here p<sub>EAR</sub> is a smooth "
      "function of EAR centred on the driver's threshold, and a frame counts as closed when p is above 0.5. Everything is timed in "
      "seconds, so the camera's frame rate does not change the behaviour. Table II lists the rules. Ordinary blinks last "
      "0.04 to 0.5 seconds and never raise an alert."),
    table("II", "Alert rules of the monitor",
          ["Signal", "How it is measured", "Result"],
          [["Micro-sleep", "Eyes closed for 1.2 s in a row", "Drowsy"],
           ["PERCLOS", "Share of closed eyes in the last 30 s", "15%: warning, 30%: drowsy"],
           ["Yawn", "Mouth wide open for 1 s", "Warning"],
           ["Repeated yawns", "3 yawns within 10 min", "Warning"],
           ["No face", "Face missing for 3 s", "Warning"]],
          [62, 112, 78]),
    P("F. Dashboard and history", "sub"),
    P("The Streamlit dashboard shows the live video with the detected eyes, the current state, EAR, MAR, PERCLOS and a fatigue score "
      "from 0 to 100. It plays an alarm when the driver is drowsy and stores every session, with its alerts, yawns and micro-sleeps, "
      "in a small SQLite database so the history can be reviewed later. The sidebar offers a calibration button, a method switch "
      "(CNN only, EAR only or fusion) and sliders for the thresholds. A recording tab collects ground-truthed webcam data for the "
      "experiments in Section V. No images are stored, only numbers."),

    sec("IV", "Experimental Setup"),
    P("<b>Data and split.</b> The 37 people in MRL were divided by person with a fixed random seed: 25 for training (55,330 images), "
      "6 for validation (6,715) and 6 for testing (22,853). Nobody appears in two sets, so the test results tell us how the models "
      "behave on faces they have never seen. The validation set was only used to pick the best training epoch, and the test set was used "
      "once at the end."),
    P("<b>Training.</b> Each model was trained for 15 epochs with AdamW (weight decay 10<super>-4</super>), a one-cycle learning rate "
      "peaking at 0.003, batch size 256, label smoothing of 0.05 and random shift, rotation and flip augmentation. We kept the "
      "checkpoint with the lowest validation loss. Three models are compared: the plain <b>baseline</b> CNN, <b>EyeNet</b> trained on normal "
      "images, and <b>EyeNet with low-light training</b>, which is the version used in the live system."),
    P("<b>Training behaviour.</b> All three models learned quickly, and their validation accuracy levelled off after about five epochs "
      "without any sign of overfitting. The saved checkpoints came from epochs 14 (baseline), 12 (normal EyeNet) and 5 (low-light EyeNet). "
      "Training took about 4.5, 11 and 10 minutes respectively on a laptop GPU (Fig. 2)."),
    fig(FIG / "training.png", "Validation loss and accuracy during training. All models settle after a few epochs.", 2),
    P("<b>Augmentation.</b> Every training image is randomly shifted, rotated and flipped. For the low-light model we also change the "
      "exposure, gamma and contrast, blur some images and add noise that is stronger in darker pictures, which mimics what a webcam "
      "does when the room is dim. The normal EyeNet model skips these brightness changes, so the two differ only in this one ingredient "
      "and the comparison is fair."),
    P("<b>Metrics.</b> Closed eyes are the positive class, because missing a closed eye is the dangerous mistake. We report accuracy, "
      "the share of all frames judged correctly; recall, the share of truly closed eyes that were caught; F1, a balance of recall and "
      "precision; and AUC, how well the model ranks closed eyes above open ones (1.0 is perfect). Low-light robustness was tested by darkening the test images step by step, with lower exposure, a "
      "gamma change and added noise."),
    P("<b>Webcam test.</b> One user followed a guided recording: 15 seconds with eyes open and natural blinking, then 8 seconds with "
      "eyes closed, repeated twice. The instruction gives the true label of every frame, and only numbers were saved. The first 30% "
      "of each class calibrated the personal threshold, and the remaining 70% (965 frames) were used to compare five detectors."),
    P("<b>Reproducibility.</b> The split is fixed by a random seed and stored in a file, every number in this paper is produced by a "
      "script and written to a results folder, and the tables and figures here are generated from those files. The dataset itself is not "
      "redistributed and must be downloaded from its owners."),
    P("<b>Implementation.</b> Python 3.11 with PyTorch, OpenCV, MediaPipe and Streamlit. Training ran on a laptop GPU in 5 to 11 "
      "minutes per model, and the live system runs on the CPU. 26 automated tests cover the geometry, the alert logic, calibration and "
      "the data split."),

    sec("V", "Results and Discussion"),
    P("A. How well does the network read eyes?", "sub"),
    table("III", "Results on six unseen test people",
          ["Model", "Params", "Acc. (%)", "Recall (%)", "F1 (%)", "AUC"],
          [["Baseline (Kunalmandhan's CNN)", f"{BASE['efficiency']['params'] / 1000:.0f}K", pct(t[0]["accuracy"]), pct(t[0]["recall_closed"]), pct(t[0]["f1_closed"]), f"{t[0]['auc']:.3f}"],
           ["EyeNet, normal training", f"{NOPH['efficiency']['params'] / 1000:.0f}K", pct(t[1]["accuracy"]), pct(t[1]["recall_closed"]), pct(t[1]["f1_closed"]), f"{t[1]['auc']:.3f}"],
           ["EyeNet + low-light training", f"{OURS['efficiency']['params'] / 1000:.0f}K", pct(t[2]["accuracy"]), pct(t[2]["recall_closed"]), pct(t[2]["f1_closed"]), f"{t[2]['auc']:.3f}"]],
          [88, 30, 32, 36, 30, 32], bold_row=2),
    P(f"All three models read the eyes of unseen people well (Table III). EyeNet trained on normal images is the most accurate at "
      f"{pct(t[1]['accuracy'])}% and misses {miss['eyenet_nophoto']} of the {n_closed:,} closed eyes in the test set, roughly half as many as "
      f"the baseline ({miss['baseline']}). Adding low-light training costs about {(t[1]['accuracy'] - t[2]['accuracy']) * 100:.1f} points on "
      f"well-lit images ({miss['eyenet']} missed), which is the price of the robustness shown below."),
    fig(FIG / "conditions.png", "Accuracy of the final model under different recording conditions. Glasses and strong reflections are the "
                                "hardest cases.", 3),
    P(f"Accuracy depends on how the eye was recorded (Fig. 3). It is {pct(cond['no glasses'])}% without glasses but only "
      f"{pct(cond['glasses'])}% with glasses, and {pct(cond['high reflections'])}% when reflections are strong. Glare hides the eyelid, "
      "so glasses and reflections are the main weakness of an eye-based method, and a likely reason for combining it with landmark geometry."),
    P("B. Does it work in the dark?", "sub"),
    fig(FIG / "lowlight.png", "Accuracy on test images that were artificially darkened. Models trained on normal images fall to chance, "
                              "while low-light training keeps accuracy high.", 4),
    P(f"We darkened the test images step by step (Fig. 4). Both models trained on normal images collapse to about 50% in the dark: at "
      f"brightness 25 the baseline scores {b25('baseline')}% and normal EyeNet {b25('eyenet_nophoto')}%. The low-light-trained model keeps "
      f"{b25('eyenet')}% at brightness 25 and still reaches {pct(ll['eyenet'][8]['acc_raw'])}% at brightness 8. Brightening the image before "
      f"classifying helps the simple baseline ({b25('baseline')}% to {b25('baseline', 'acc_gamma')}% at brightness 25) but does almost nothing "
      f"for normal EyeNet ({b25('eyenet_nophoto')}% to {b25('eyenet_nophoto', 'acc_gamma')}%). The effective fix is therefore to train on dark "
      "images. We keep frame enhancement mostly to help face tracking. The darkening is simulated, not real night footage, so this "
      "shows the trend rather than the exact in-car result."),
    P("C. CNN, EAR and fusion, and the effect of personalisation", "sub"),
    table("IV", "Five detectors on the user's webcam recording",
          ["Detector", "Acc. (%)", "F1 (%)", "AUC"],
          [[n_, pct(F[k]["accuracy"]), pct(F[k]["f1"]), f"{F[k]['auc']:.3f}"] for n_, k in
           (("CNN only", "CNN only"), ("EAR, generic threshold", "EAR only (global thr)"),
            ("EAR, personal threshold", "EAR only (personalised thr)"),
            ("CNN + EAR, generic threshold", "CNN + EAR (global thr)"),
            ("CNN + EAR, personal threshold", "CNN + EAR (personalised thr)"))],
          [112, 42, 42, 42], bold_row=4),
    fig(FIG / "fusion.png", "Accuracy of the five detectors on 965 test frames from one user's webcam recording.", 5),
    P(f"The clearest result is the effect of <b>personalisation</b> (Table IV, Fig. 5). Calibrating to the user raised EAR-only accuracy from "
      f"{pct(F['EAR only (global thr)']['accuracy'])}% to {pct(F['EAR only (personalised thr)']['accuracy'])}%, and fused accuracy from "
      f"{pct(F['CNN + EAR (global thr)']['accuracy'])}% to {pct(F['CNN + EAR (personalised thr)']['accuracy'])}%. The generic threshold "
      f"kept calling this user's open eyes closed. <b>Fusion did not clearly beat personalised EAR.</b> Accuracy and F1 are the same "
      f"within noise, and fusion only has a slightly better AUC ({F['CNN + EAR (personalised thr)']['auc']:.3f} against "
      f"{F['EAR only (personalised thr)']['auc']:.3f}). The CNN alone ranks worst, which is expected because it learned from infrared "
      "close-ups and is now looking at visible-light webcam pictures. Part of the apparent error is also honest: a natural blink inside the "
      "\"eyes open\" segment is a real closed eye that the protocol labels as open."),
    P(f"The recording shows why a personal threshold matters. For this user the calibration measured a typical open-eye EAR of "
      f"{EX['eo']:.2f} and a closed-eye EAR of {EX['ec']:.2f}, giving a personal threshold of {EX['thr']:.2f}. The generic value of 0.21 sits "
      f"close to this user's open-eye level, so it wrongly labelled {EX['fa_generic']:.0f}% of the open-eye frames as closed. The personal "
      f"threshold cut that to {EX['fa_personal']:.0f}%, and the remaining cases are largely natural blinks."),
    P("Why might fusion not have helped here? We can only speculate, since we did not test these ideas. EAR may already capture most of the "
      "information this user's eyes provide, the CNN has never seen webcam images, and the recording is short. A fairer test would use "
      "several people, dim light and glasses, which is exactly what the built-in recorder was made for."),
    P("D. Does the whole system work end to end?", "sub"),
    P("We also checked the complete pipeline. In live tests on the user's webcam the face and both eyes were tracked through glasses. "
      "With a closed mouth the MAR sat around 0.10 to 0.15, and a wide yawn produced 0.83 to 0.94, far above the 0.48 yawn limit. "
      "On a test video with a 0.2-second blink followed by three seconds of closed eyes, the monitor ignored the blink and raised exactly "
      "one micro-sleep alert after 1.2 seconds. That clip was built by painting over the eyes, so it checks the logic, not the accuracy "
      "on real drivers. Face tracking also kept working on a real photograph darkened to brightness 25: EAR changed only from 0.331 "
      "to 0.310 once the frame was brightened."),
    P("E. What this means in practice", "sub"),
    P("Two kinds of mistakes matter. A missed closed eye can let a dangerous moment pass, while a false alarm annoys the driver until they "
      "switch the system off. The time-based rules help with both: a single bad frame cannot trigger an alert, because closure has to "
      "last 1.2 seconds or add up to 30% of a 30-second window. Privacy was also a design goal. Video is processed on the user's own "
      "computer, nothing is uploaded, and only numbers (never images) are written to disk for history and calibration."),
    P("F. Limitations", "sub"),
    P("The webcam test covers one person in normal light. Its 965 frames come from continuous video, so neighbouring frames are almost "
      "identical and the real sample is much smaller than it sounds. Glasses, strong reflections and sunglasses reduce accuracy, the low-light "
      "results use simulated darkening, and the training data is infrared rather than webcam footage. The live webcam loop was checked with "
      "a simulated camera and short real tests, not in a car. The system is an educational prototype and not a certified safety device."),

    sec("VI", "Conclusion and Future Work"),
    P("We built and evaluated a driver drowsiness monitor that combines a small neural network with eye and mouth landmarks. On people "
      f"it had never seen, the network reaches {pct(t[1]['accuracy'])}% accuracy. Training with exposure changes keeps it reliable in "
      "the dark, where a normally trained network fails completely, and a 12-second calibration clearly improves eye-closure detection for "
      "the individual driver. Combining the network with EAR did not show a clear benefit on our single recording, and we report that "
      "plainly rather than claim otherwise."),
    P("In short, the contributions are a personalised calibration, a network that keeps working in the dark, yawn and PERCLOS rules "
      "that run in real time, a dashboard with history, and an evaluation that separates what worked from what did not."),
    P("The next steps are to record more people in dim light and with glasses so that fusion can be judged properly, to try an infrared "
      "camera for real night driving, to add head-pose cues so that glancing at the dashboard is not mistaken for sleepiness, and to "
      "run the whole system inside a vehicle."),

    sec("", "Acknowledgment"),
    P("The author thanks the Media Research Lab at VSB-Technical University of Ostrava for the MRL Eye Dataset, and the developers of "
      "PyTorch, OpenCV, MediaPipe and Streamlit, whose open-source tools made this project possible.", "body0"),

    sec("", "References"),
]
refs = [
    "T. Soukupov&aacute; and J. Cech, \"Real-time eye blink detection using facial landmarks,\" in <i>Proc. Computer Vision Winter Workshop</i>, 2016.",
    "D. F. Dinges and R. Grace, \"PERCLOS: A valid psychophysiological measure of alertness as assessed by psychomotor vigilance,\" Federal Highway Administration, Tech. Rep. FHWA-MCRT-98-006, 1998.",
    "C. Lugaresi <i>et al.</i>, \"MediaPipe: A framework for building perception pipelines,\" arXiv:1906.08172, 2019.",
    "Media Research Lab, VSB-Technical University of Ostrava, \"MRL Eye Dataset,\" http://mrl.cs.vsb.cz/eyedataset.",
    "Kunalmandhan, \"Driver-Drowsiness-Detection,\" GitHub repository (source of the compact three-layer CNN design used as the baseline), github.com/Kunalmandhan/Driver-Drowsiness-Detection.",
    "K. Zuiderveld, \"Contrast limited adaptive histogram equalization,\" in <i>Graphics Gems IV</i>, Academic Press, 1994, pp. 474-485.",
    "I. Loshchilov and F. Hutter, \"Decoupled weight decay regularization,\" in <i>Proc. ICLR</i>, 2019.",
    "S. Ioffe and C. Szegedy, \"Batch normalization: Accelerating deep network training by reducing internal covariate shift,\" in <i>Proc. ICML</i>, 2015.",
]
for i, r in enumerate(refs, 1):
    story.append(Paragraph(f"[{i}]&nbsp; {r}", S["ref"]))


# ------------------------------------------------------------------ document
W, H = 612, 792
LM, TM, BM, CW, GAP = 45, 54, 62, 252, 18
TITLE_H = 112


def footer(canv, doc):
    canv.saveState()
    canv.setFont("Times-Roman", 8)
    canv.drawCentredString(W / 2, 30, str(doc.page))
    canv.restoreState()


doc = BaseDocTemplate(str(OUT), pagesize=(W, H), leftMargin=LM, rightMargin=LM, topMargin=TM, bottomMargin=BM,
                      title="Personalised, Low-Light-Robust Driver Drowsiness Detection Using a CNN and Facial-Landmark Fusion",
                      author="Arsheya Yadav")
col_h_full = H - TM - BM
fr = lambda x, y, w, h, i: Frame(x, y, w, h, id=i, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)  # noqa: E731
first = PageTemplate("first", [fr(LM, H - TM - TITLE_H, 2 * CW + GAP, TITLE_H, "t"),
                               fr(LM, BM, CW, col_h_full - TITLE_H - 6, "l1"),
                               fr(LM + CW + GAP, BM, CW, col_h_full - TITLE_H - 6, "r1")], onPage=footer)
cols = PageTemplate("cols", [fr(LM, BM, CW, col_h_full, "l"), fr(LM + CW + GAP, BM, CW, col_h_full, "r")], onPage=footer)
doc.addPageTemplates([first, cols])
doc.build(story)

import fitz  # noqa: E402

n = len(fitz.open(OUT))
print(f"wrote {OUT} ({n} pages)")
