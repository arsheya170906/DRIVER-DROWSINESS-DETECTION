"""Evaluate all trained CNNs on the held-out *test subjects* and write results/ (json, tables, figures).

    python scripts/evaluate.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from drowsy import config, data, evaluate as E  # noqa: E402

MODELS = {   # checkpoint name -> label used in the report
    "baseline": "Baseline CNN (reference arch.)",
    "eyenet_nophoto": "EyeNet (no photometric aug.)",
    "eyenet": "EyeNet + photometric aug. (ours)",
}
R = config.RESULTS_DIR
(R / "figures").mkdir(parents=True, exist_ok=True)

ds = data.load_cache()
sp = data.get_splits(ds)
test = sp["test"]
print(f"test subjects={sorted(set(test.meta['subject'].tolist()))}  n={len(test)}")

out = {"splits": {k: {"n": len(v), "subjects": sorted(set(v.meta["subject"].tolist()))} for k, v in sp.items()},
       "models": {}}
probs = {}
for name, label in MODELS.items():
    if not (config.MODELS_DIR / f"{name}.pt").exists():
        print("skip", name)
        continue
    net = E.load_model(name)
    p = E.test_probs(net, test.X)
    probs[name] = p
    out["models"][name] = {
        "label": label,
        "test": E.metrics(test.y, p),
        "per_condition": E.per_condition(test, p),
        "lowlight": E.lowlight_sweep(net, test),
        "efficiency": E.latency_ms(name),
    }
    m = out["models"][name]["test"]
    print(f"{label:38s} acc={m['accuracy']:.4f} f1={m['f1_closed']:.4f} auc={m['auc']:.4f}")

(R / "metrics.json").write_text(json.dumps(out, indent=2))

# ---------------------------------------------------------------- figures
colors = {"baseline": "#8c8c8c", "eyenet_nophoto": "#4c78a8", "eyenet": "#e4572e"}

fig, ax = plt.subplots(figsize=(5, 4.5))
for name, p in probs.items():
    fpr, tpr = E.roc_points(test.y, p)
    ax.plot(fpr, tpr, color=colors[name], label=f"{MODELS[name]} (AUC {out['models'][name]['test']['auc']:.4f})")
ax.plot([0, 1], [0, 1], "k:", lw=0.8)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (closed eyes)")
ax.set_title("ROC on held-out subjects"); ax.legend(fontsize=7, loc="lower right"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(R / "figures" / "roc.png", dpi=160); plt.close(fig)

names = list(probs)
fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.4))
for ax, name in zip(np.atleast_1d(axes), names):
    cm = np.array(out["models"][name]["test"]["confusion"])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
    ax.set_xticks([0, 1], ["open", "closed"]); ax.set_yticks([0, 1], ["open", "closed"])
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(MODELS[name], fontsize=8)
fig.tight_layout(); fig.savefig(R / "figures" / "confusion.png", dpi=160); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for name in names:
    ll = out["models"][name]["lowlight"]
    b = [r["mean_brightness"] for r in ll]
    for ax, key in zip(axes, ("acc_raw", "acc_gamma", "acc_enhanced")):
        ax.plot(b, [r[key] for r in ll], "o-", color=colors[name], label=MODELS[name])
for ax, t in zip(axes, ("No enhancement", "Gamma lift only", "Gamma lift + CLAHE")):
    ax.set_title(t); ax.set_xlabel("mean image brightness (0-255)"); ax.grid(alpha=0.3); ax.invert_xaxis()
axes[0].set_ylabel("test accuracy"); axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(R / "figures" / "lowlight.png", dpi=160); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for name in names:
    h = json.loads((R / "history" / f"{name}.json").read_text())
    axes[0].plot(h["train_loss"], color=colors[name], ls="--")
    axes[0].plot(h["val_loss"], color=colors[name], label=MODELS[name])
    axes[1].plot(h["val_acc"], color=colors[name], label=MODELS[name])
axes[0].set_title("Loss (dashed = train, solid = val)"); axes[1].set_title("Validation accuracy")
for ax in axes:
    ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(R / "figures" / "training_curves.png", dpi=160); plt.close(fig)

# per-condition bar chart for our model
if "eyenet" in out["models"]:
    rows = out["models"]["eyenet"]["per_condition"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh([f"{r['condition']} (n={r['n']:,})" for r in rows], [r["accuracy"] for r in rows], color="#e4572e")
    ax.set_xlim(0.8, 1.0); ax.set_xlabel("accuracy"); ax.set_title("EyeNet accuracy by recording condition")
    ax.invert_yaxis(); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(R / "figures" / "per_condition.png", dpi=160); plt.close(fig)

# ---------------------------------------------------------------- markdown tables
md = ["## Held-out test subjects\n", "| Model | Params | CPU ms/frame | Accuracy | Precision (closed) | Recall (closed) | F1 (closed) | AUC |",
      "|---|---|---|---|---|---|---|---|"]
for name in names:
    m, e = out["models"][name]["test"], out["models"][name]["efficiency"]
    md.append(f"| {MODELS[name]} | {e['params']:,} | {e['cpu_ms_per_frame']:.2f} | {m['accuracy']:.4f} | "
              f"{m['precision_closed']:.4f} | {m['recall_closed']:.4f} | {m['f1_closed']:.4f} | {m['auc']:.4f} |")
md += ["\n## Low-light robustness (test accuracy on synthetically darkened images)\n",
       "| Brightness level | " + " | ".join(f"{MODELS[n]} raw / gamma / gamma+CLAHE" for n in names) + " |",
       "|---|" + "---|" * len(names)]
levels = out["models"][names[0]]["lowlight"]
for i, r in enumerate(levels):
    cells = [" / ".join(f"{out['models'][n]['lowlight'][i][k]:.3f}" for k in ("acc_raw", "acc_gamma", "acc_enhanced")) for n in names]
    md.append(f"| {r['mean_brightness']:.0f} | " + " | ".join(cells) + " |")
if "eyenet" in out["models"]:
    md += ["\n## EyeNet accuracy by condition\n", "| Group | Condition | n | Accuracy | F1 (closed) |", "|---|---|---|---|---|"]
    for r in out["models"]["eyenet"]["per_condition"]:
        md.append(f"| {r['group']} | {r['condition']} | {r['n']:,} | {r['accuracy']:.4f} | {r['f1_closed']:.4f} |")
(R / "tables.md").write_text("\n".join(md) + "\n")
print("wrote", R / "metrics.json", R / "tables.md", "and figures")
