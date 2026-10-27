"""Statistical-rigour experiments for the paper -> results/extra_metrics.json, results/extra_tables.md

  1. Multi-seed: every configuration was trained with several seeds (42, 1, 2); report mean +- std.
  2. Per-subject accuracy on the six held-out people, and a subject-level (cluster) bootstrap 95% CI.
  3. Paired subject-level bootstrap of the difference between configurations.
  4. Low-light generalisation: darkening models that were NOT used in training augmentation
     (photon-limited shot noise, uneven side illumination) in addition to the in-family sweep.

    python scripts/evaluate_extra.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from drowsy import config, data, evaluate as E, lowlight  # noqa: E402

CONFIGS = {"baseline": "Baseline (Kunalmandhan's CNN)", "eyenet_nophoto": "EyeNet, normal training",
           "eyenet": "EyeNet + low-light training"}
SEEDS = {42: "", 1: "_s1", 2: "_s2"}
LEVELS = (0.2, 0.4, 0.6, 0.8)
rng_boot = np.random.default_rng(0)

ds = data.load_cache()
test = data.get_splits(ds)["test"]
subj = test.meta["subject"]
subjects = np.unique(subj)
y = test.y


def ckpt(cfg, seed):
    return f"{cfg}{SEEDS[seed]}"


def available(cfg):
    return [s for s in SEEDS if (config.MODELS_DIR / f"{ckpt(cfg, s)}.pt").exists()]


def acc_by_subject(p_open):
    pred = (p_open > 0.5).astype(int)
    return {int(s): float((pred[subj == s] == y[subj == s]).mean()) for s in subjects}


def cluster_boot(correct, reps=5000):
    """Resample *subjects* with replacement; accuracy = pooled over the resampled subjects' images."""
    per = {s: (int(correct[subj == s].sum()), int((subj == s).sum())) for s in subjects}
    out = []
    for _ in range(reps):
        pick = rng_boot.choice(subjects, len(subjects), replace=True)
        c = sum(per[s][0] for s in pick)
        n = sum(per[s][1] for s in pick)
        out.append(c / n)
    return np.array(out)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


res = {"seeds": {}, "per_subject": {}, "bootstrap": {}, "paired": {}, "alt_lowlight": {}, "insample_lowlight": {}}
correct = {}
probs = {}
for cfg in CONFIGS:
    for s in available(cfg):
        name = ckpt(cfg, s)
        net = E.load_model(name)
        p = E.test_probs(net, test.X)
        probs[name] = p
        m = E.metrics(y, p)
        correct[name] = ((p > 0.5).astype(int) == y)
        res["seeds"].setdefault(cfg, {})[str(s)] = {k: m[k] for k in ("accuracy", "f1_closed", "recall_closed", "auc")}
        res["per_subject"][name] = acc_by_subject(p)
        # robustness: in-family sweep (raw) + two out-of-family degradations (raw)
        rng = np.random.default_rng(0)
        ins, alt = [], {"shot": [], "side": []}
        for lv in LEVELS:
            dark = np.stack([lowlight.darken_np(x, lv, rng) for x in test.X])
            ins.append({"level": lv, "brightness": float(dark.mean()), "acc": E.metrics(y, E.test_probs(net, dark))["accuracy"]})
            for kind in alt:
                d = np.stack([lowlight.degrade_alt(x, lv, kind, rng) for x in test.X])
                alt[kind].append({"level": lv, "brightness": float(d.mean()), "acc": E.metrics(y, E.test_probs(net, d))["accuracy"]})
        res["insample_lowlight"][name] = ins
        res["alt_lowlight"][name] = alt
        print(name, f"acc={m['accuracy']:.4f}", flush=True)

# multi-seed summary
summ = {}
for cfg, d in res["seeds"].items():
    a = np.array([[v[k] for k in ("accuracy", "f1_closed", "recall_closed", "auc")] for v in d.values()])
    summ[cfg] = {"n_seeds": len(d), "mean": dict(zip(("accuracy", "f1_closed", "recall_closed", "auc"), a.mean(0).tolist())),
                 "std": dict(zip(("accuracy", "f1_closed", "recall_closed", "auc"), (a.std(0, ddof=1) if len(d) > 1 else np.zeros(4)).tolist()))}
res["summary"] = summ

# cluster bootstrap CIs (seed-42 models) + paired differences
boots = {}
for cfg in CONFIGS:
    boots[cfg] = cluster_boot(correct[cfg])
    res["bootstrap"][cfg] = {"mean": float(boots[cfg].mean()), "ci95": ci(boots[cfg])}


def paired(a, b, reps=5000):
    pa = {s: (int(correct[a][subj == s].sum()), int((subj == s).sum())) for s in subjects}
    pb = {s: (int(correct[b][subj == s].sum()), int((subj == s).sum())) for s in subjects}
    out = []
    for _ in range(reps):
        pick = rng_boot.choice(subjects, len(subjects), replace=True)
        n = sum(pa[s][1] for s in pick)
        out.append(sum(pa[s][0] for s in pick) / n - sum(pb[s][0] for s in pick) / n)
    out = np.array(out)
    return {"diff_mean": float(out.mean()), "ci95": ci(out), "frac_a_better": float((out > 0).mean())}


res["paired"]["eyenet_nophoto - baseline"] = paired("eyenet_nophoto", "baseline")
res["paired"]["eyenet - baseline"] = paired("eyenet", "baseline")
res["paired"]["eyenet_nophoto - eyenet"] = paired("eyenet_nophoto", "eyenet")
(config.RESULTS_DIR / "extra_metrics.json").write_text(json.dumps(res, indent=2))

# ------------------------------------------------------------------ markdown
md = ["## Multi-seed results (mean +- std over seeds; same person-level split)\n",
      "| Model | seeds | Accuracy (%) | F1 closed (%) | Recall closed (%) | AUC |", "|---|---|---|---|---|---|"]
for cfg, lab in CONFIGS.items():
    s = summ[cfg]
    f = lambda k, sc=100: f"{s['mean'][k] * sc:.2f} +- {s['std'][k] * sc:.2f}" if k != "auc" else f"{s['mean'][k]:.4f} +- {s['std'][k]:.4f}"  # noqa: E731
    md.append(f"| {lab} | {s['n_seeds']} | {f('accuracy')} | {f('f1_closed')} | {f('recall_closed')} | {f('auc')} |")
md += ["\n## Seed-42 accuracy with subject-level 95% bootstrap CI\n", "| Model | Accuracy (%) | 95% CI |", "|---|---|---|"]
for cfg, lab in CONFIGS.items():
    b = res["bootstrap"][cfg]
    md.append(f"| {lab} | {res['seeds'][cfg]['42']['accuracy'] * 100:.2f} | {b['ci95'][0] * 100:.2f} - {b['ci95'][1] * 100:.2f} |")
md += ["\n## Paired differences (accuracy points, subject bootstrap)\n", "| Comparison | mean diff | 95% CI | P(first better) |", "|---|---|---|---|"]
for k, v in res["paired"].items():
    md.append(f"| {k} | {v['diff_mean'] * 100:+.2f} | {v['ci95'][0] * 100:+.2f} to {v['ci95'][1] * 100:+.2f} | {v['frac_a_better']:.2f} |")
md += ["\n## Per-subject accuracy, seed 42 (%)\n", "| Model | " + " | ".join(f"s{int(s):04d}" for s in subjects) + " |", "|---|" + "---|" * len(subjects)]
for cfg, lab in CONFIGS.items():
    md.append(f"| {lab} | " + " | ".join(f"{res['per_subject'][cfg][int(s)] * 100:.1f}" for s in subjects) + " |")
for title, key in (("In-family darkening (same family as the training augmentation)", "insample_lowlight"),
                   ("Out-of-family: photon-limited shot noise", "shot"), ("Out-of-family: uneven side illumination", "side")):
    md += [f"\n## {title}: accuracy (%), mean over seeds\n", "| Level | brightness | " + " | ".join(CONFIGS.values()) + " |", "|---|---|" + "---|" * len(CONFIGS)]
    for i, lv in enumerate(LEVELS):
        row, br = [], None
        for cfg in CONFIGS:
            vals = []
            for s in available(cfg):
                r = res[key if key == "insample_lowlight" else "alt_lowlight"][ckpt(cfg, s)]
                r = r if key == "insample_lowlight" else r[key]
                vals.append(r[i]["acc"]); br = r[i]["brightness"]
            row.append(f"{np.mean(vals) * 100:.1f} +- {np.std(vals, ddof=1) * 100 if len(vals) > 1 else 0:.1f}")
        md.append(f"| {lv} | {br:.0f} | " + " | ".join(row) + " |")
(config.RESULTS_DIR / "extra_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
