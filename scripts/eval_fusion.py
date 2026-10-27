"""CNN-only vs EAR-only vs CNN+EAR, and global vs personalised EAR threshold.

Reads results/fusion_data/*.csv (made by collect_fusion_data.py) and writes results/fusion_tables.md,
results/fusion_metrics.json and results/figures/fusion.png.

Protocol for the personalised threshold: for each (subject) the *first 30 %* of that subject's frames
(chronological, per class) are used as the calibration set, exactly as the dashboard calibration would,
and all methods are scored on the remaining 70 %.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, roc_auc_score  # noqa: E402

from drowsy import config, fusion  # noqa: E402
from drowsy.calibration import compute_profile  # noqa: E402

R = config.RESULTS_DIR
files = sorted((R / "fusion_data").glob("*.csv"))
if not files:
    sys.exit("No data in results/fusion_data/. Run scripts/collect_fusion_data.py first.")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
print(df.groupby(["subject", "condition", "closed"]).size())

# ---- calibration / test split (chronological, per subject-condition-class)
df["idx"] = df.groupby(["subject", "condition", "closed"]).cumcount()
df["n"] = df.groupby(["subject", "condition", "closed"])["idx"].transform("max") + 1
df["is_cal"] = df["idx"] < 0.3 * df["n"]
# calibrate on the *normal-light* data of each subject only (a driver calibrates once, in good light)
cal_cond = "normal" if "normal" in set(df["condition"]) else df["condition"].iloc[0]


def profile_for(subject):
    c = df[(df.subject == subject) & (df.condition == cal_cond) & df.is_cal]
    o, cl = c[c.closed == 0], c[c.closed == 1]
    if len(o) < 10:
        return None
    return compute_profile(subject, o.ear.values, np.zeros(1), cl.ear.values if len(cl) > 5 else None)


GLOBAL_THR = config.DEFAULT_EAR_THRESHOLD
test = df[~df.is_cal].copy()
profiles = {s: profile_for(s) for s in test.subject.unique()}
test["thr_personal"] = test.subject.map(lambda s: profiles[s].ear_threshold if profiles[s] else GLOBAL_THR)

methods = {
    "CNN only": lambda d: d.p_cnn.values,
    "EAR only (global thr)": lambda d: [fusion.ear_closed_prob(e, GLOBAL_THR) for e in d.ear],
    "EAR only (personalised thr)": lambda d: [fusion.ear_closed_prob(e, t) for e, t in zip(d.ear, d.thr_personal)],
    "CNN + EAR (global thr)": lambda d: [fusion.fuse(c, fusion.ear_closed_prob(e, GLOBAL_THR)) for c, e in zip(d.p_cnn, d.ear)],
    "CNN + EAR (personalised thr)": lambda d: [fusion.fuse(c, fusion.ear_closed_prob(e, t)) for c, e, t in
                                              zip(d.p_cnn, d.ear, d.thr_personal)],
}


def score(d):
    out = {}
    for name, fn in methods.items():
        p = np.asarray(fn(d), dtype=float)
        pred = (p > 0.5).astype(int)
        out[name] = dict(n=len(d), accuracy=accuracy_score(d.closed, pred),
                         precision=precision_score(d.closed, pred, zero_division=0),
                         recall=recall_score(d.closed, pred, zero_division=0),
                         f1=f1_score(d.closed, pred, zero_division=0),
                         auc=roc_auc_score(d.closed, p) if d.closed.nunique() == 2 else float("nan"))
    return out


results = {"overall": score(test)}
for cond, d in test.groupby("condition"):
    results[f"condition={cond}"] = score(d)
(R / "fusion_metrics.json").write_text(json.dumps(results, indent=2))

md = []
for k, res in results.items():
    md += [f"\n### {k}  (n={next(iter(res.values()))['n']:,})\n", "| Method | Accuracy | Precision | Recall (closed) | F1 | AUC |", "|---|---|---|---|---|---|"]
    md += [f"| {m} | {v['accuracy']:.3f} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['auc']:.3f} |" for m, v in res.items()]
(R / "fusion_tables.md").write_text("## CNN-only vs CNN + EAR\n" + "\n".join(md) + "\n")
print("\n".join(md))

conds = [k for k in results if k.startswith("condition=")] or ["overall"]
fig, ax = plt.subplots(figsize=(8, 3.8))
width = 0.8 / len(methods)
for j, m in enumerate(methods):
    ax.bar(np.arange(len(conds)) + j * width, [results[c][m]["f1"] for c in conds], width, label=m)
ax.set_xticks(np.arange(len(conds)) + 0.4 - width / 2, [c.replace("condition=", "") for c in conds])
ax.set_ylabel("F1 (closed eyes)"); ax.set_ylim(0, 1.02); ax.legend(fontsize=7, loc="lower left"); ax.grid(axis="y", alpha=0.3)
ax.set_title("Detection method comparison")
fig.tight_layout(); fig.savefig(R / "figures" / "fusion.png", dpi=160)
print("wrote results/fusion_tables.md")
