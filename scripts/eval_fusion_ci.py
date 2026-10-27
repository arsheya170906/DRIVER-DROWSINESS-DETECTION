"""Block-bootstrap confidence intervals for the webcam fusion comparison -> results/fusion_ci.json

Frames from one continuous recording are strongly autocorrelated, so a plain per-frame bootstrap would give
intervals that are far too narrow. We resample *blocks* of consecutive frames (~1 s, 15 frames) instead,
within the calibration/test protocol of scripts/eval_fusion.py (first 30 % of each class calibrates).

    python scripts/eval_fusion_ci.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from drowsy import config, fusion  # noqa: E402
from drowsy.calibration import compute_profile  # noqa: E402

BLOCK = 15
REPS = 5000
rng = np.random.default_rng(0)
df = pd.read_csv(config.RESULTS_DIR / "fusion_data" / "me_normal.csv")
df["idx"] = df.groupby("closed").cumcount()
df["n"] = df.groupby("closed")["idx"].transform("max") + 1
cal, tst = df[df.idx < 0.3 * df.n], df[df.idx >= 0.3 * df.n].reset_index(drop=True)
prof = compute_profile("x", cal[cal.closed == 0].ear.values, np.zeros(1), cal[cal.closed == 1].ear.values)
G, P = config.DEFAULT_EAR_THRESHOLD, prof.ear_threshold

pred = {
    "CNN only": tst.p_cnn.values > 0.5,
    "EAR, generic thr": np.array([fusion.ear_closed_prob(e, G) for e in tst.ear]) > 0.5,
    "EAR, personal thr": np.array([fusion.ear_closed_prob(e, P) for e in tst.ear]) > 0.5,
    "CNN+EAR, generic thr": np.array([fusion.fuse(c, fusion.ear_closed_prob(e, G)) for c, e in zip(tst.p_cnn, tst.ear)]) > 0.5,
    "CNN+EAR, personal thr": np.array([fusion.fuse(c, fusion.ear_closed_prob(e, P)) for c, e in zip(tst.p_cnn, tst.ear)]) > 0.5,
}
y = tst.closed.values.astype(bool)
corr = {k: (v == y).astype(float) for k, v in pred.items()}

# blocks never straddle the open/closed boundary: build them per class
blocks = []
for lab in (0, 1):
    ix = np.where(tst.closed.values == lab)[0]
    blocks += [ix[i:i + BLOCK] for i in range(0, len(ix), BLOCK)]
n_blocks = len(blocks)


def boot(fn):
    out = []
    for _ in range(REPS):
        pick = rng.integers(0, n_blocks, n_blocks)
        ix = np.concatenate([blocks[i] for i in pick])
        out.append(fn(ix))
    return np.array(out)


res = {"n_frames": int(len(tst)), "n_blocks": n_blocks, "block": BLOCK, "ear_open": prof.ear_open,
       "ear_closed": prof.ear_closed, "personal_thr": P, "accuracy": {}, "paired": {}}
for k, c in corr.items():
    b = boot(lambda ix, c=c: c[ix].mean())
    res["accuracy"][k] = {"point": float(c.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
for a, b_ in (("EAR, personal thr", "EAR, generic thr"), ("CNN+EAR, personal thr", "CNN+EAR, generic thr"),
              ("CNN+EAR, personal thr", "EAR, personal thr"), ("CNN+EAR, personal thr", "CNN only")):
    d = boot(lambda ix, a=a, b_=b_: corr[a][ix].mean() - corr[b_][ix].mean())
    res["paired"][f"{a} - {b_}"] = {"point": float(corr[a].mean() - corr[b_].mean()),
                                    "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                    "frac_positive": float((d > 0).mean())}
# reference: best single EAR threshold chosen *on the test frames* (an oracle upper bound for any constant threshold)
grid = np.arange(0.05, 0.40, 0.005)
accs = [((tst.ear.values < t) == y).mean() for t in grid]
res["oracle_ear_threshold"] = {"thr": float(grid[int(np.argmax(accs))]), "accuracy": float(max(accs))}
res["generic_thr"] = G
(config.RESULTS_DIR / "fusion_ci.json").write_text(json.dumps(res, indent=2))
print("oracle EAR threshold:", res["oracle_ear_threshold"], "personal:", round(P, 3), "generic:", G)
for k, v in res["accuracy"].items():
    print(f"{k:24s} {v['point'] * 100:5.1f}  [{v['ci95'][0] * 100:5.1f}, {v['ci95'][1] * 100:5.1f}]")
for k, v in res["paired"].items():
    print(f"{k:50s} {v['point'] * 100:+5.1f}  [{v['ci95'][0] * 100:+5.1f}, {v['ci95'][1] * 100:+5.1f}]  P(>0)={v['frac_positive']:.2f}")
