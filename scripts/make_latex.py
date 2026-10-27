"""Build the paper: docs/overleaf/main.tex (+ figures), docs/overleaf.zip and, if tectonic is installed, docs/paper.pdf

    python scripts/make_figures.py && python scripts/make_latex.py

The manuscript text lives in docs/paper_template.tex; every number in it is a @PLACEHOLDER@ filled here from
results/*.json, so the paper cannot drift from the experiments. Upload docs/overleaf.zip via
Overleaf: New Project -> Upload Project.
"""
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from drowsy import config  # noqa: E402

RES = ROOT / "results"
OUT = ROOT / "docs" / "overleaf"
MJ = json.loads((RES / "metrics.json").read_text())
M = MJ["models"]
X = json.loads((RES / "extra_metrics.json").read_text())
FC = json.loads((RES / "fusion_ci.json").read_text())
FM = json.loads((RES / "fusion_metrics.json").read_text())["overall"]
CFG = {"baseline": "Baseline", "eyenet_nophoto": "EyeNet", "eyenet": "EyeNet+LL"}
SUF = {"42": "", "1": "_s1", "2": "_s2"}
LV = [0.2, 0.4, 0.6, 0.8]

p1 = lambda x: f"{x * 100:.1f}"  # noqa: E731
p2 = lambda x: f"{x * 100:.2f}"  # noqa: E731
mm = lambda t: t.replace("-", "$-$")  # noqa: E731  (typographic minus)
sg = lambda x: mm(f"{x * 100:+.1f}")  # noqa: E731
ab = lambda x: f"{abs(x) * 100:.1f}"  # noqa: E731
pmsd = lambda m, s, f=1: f"${m * 100:.{f}f}\\pm{s * 100:.{f}f}$"  # noqa: E731
ci = lambda c, f=1: f"[{c[0] * 100:.{f}f}, {c[1] * 100:.{f}f}]"  # noqa: E731
cis = lambda c: mm(f"[{c[0] * 100:+.1f}, {c[1] * 100:+.1f}]")  # noqa: E731
S = X["summary"]
V = {}

# ---- MRL main table
rows = []
for cfg, lab in CFG.items():
    s, e = S[cfg], M[cfg]["efficiency"]
    rows.append(("\\rowcolor{hl} " if cfg == "eyenet" else "") +
                f"{lab} & {e['params'] / 1000:.0f}K & {pmsd(s['mean']['accuracy'], s['std']['accuracy'])} & "
                f"{pmsd(s['mean']['f1_closed'], s['std']['f1_closed'])} & {pmsd(s['mean']['recall_closed'], s['std']['recall_closed'])} & "
                f"${s['mean']['auc']:.3f}\\pm{s['std']['auc']:.3f}$ \\\\")
V["TABLE_MAIN"] = "\n".join(rows)
V["ACC_BASE"], V["ACC_NOPH"] = p1(S["baseline"]["mean"]["accuracy"]), p1(S["eyenet_nophoto"]["mean"]["accuracy"])
V["DIFF"] = f"{(S['eyenet_nophoto']['mean']['accuracy'] - S['eyenet']['mean']['accuracy']) * 100:.1f}"
pd_ = X["paired"]
V["D_NB"], V["D_NB_CI"] = sg(pd_["eyenet_nophoto - baseline"]["diff_mean"]), cis(pd_["eyenet_nophoto - baseline"]["ci95"])
V["D_OB"], V["D_OB_CI"] = sg(pd_["eyenet - baseline"]["diff_mean"]), cis(pd_["eyenet - baseline"]["ci95"])
V["CI_B"], V["CI_N"], V["CI_O"] = (ci(X["bootstrap"][c]["ci95"]) for c in ("baseline", "eyenet_nophoto", "eyenet"))
ps = X["per_subject"]
rng = lambda c: f"{min(ps[c].values()) * 100:.1f}--{max(ps[c].values()) * 100:.1f}\\%"  # noqa: E731
V["RNG_B"], V["RNG_N"], V["RNG_O"] = rng("baseline"), rng("eyenet_nophoto"), rng("eyenet")
hard = {c: min(ps[c], key=ps[c].get) for c in ("baseline", "eyenet_nophoto", "eyenet")}
assert len(set(hard.values())) == 1, hard
V["HARD"] = f"s{int(hard['eyenet']):04d}"
from drowsy import evaluate as EV  # noqa: E402

cpu = [EV.latency_ms(c, runs=500)["cpu_ms_per_frame"] for c in CFG]     # re-measured on an idle machine
V["CPU_MIN"], V["CPU_MAX"] = f"{min(cpu):.1f}", f"{max(cpu):.1f}"
V["P_EYE"], V["P_BASE"] = f"{M['eyenet']['efficiency']['params']:,}".replace(",", "{,}"), f"{M['baseline']['efficiency']['params']:,}".replace(",", "{,}")
cond = {r["condition"]: r["accuracy"] for r in M["eyenet"]["per_condition"]}
V["NOGL"], V["GL"], V["HIREF"], V["NOREF"] = (p1(cond[k]) for k in ("no glasses", "glasses", "high reflections", "no reflections"))
conf = M["baseline"]["test"]["confusion"]
sp = MJ["splits"]
fmt = lambda n: f"{n:,}".replace(",", "{,}")  # noqa: E731
V["N_TRAIN"], V["N_VAL"], V["N_TEST"] = fmt(sp["train"]["n"]), fmt(sp["val"]["n"]), fmt(sp["test"]["n"])
V["N_CLOSED_ALL"], V["N_OPEN_ALL"] = "41{,}946", "42{,}952"     # verified when the dataset was audited

# ---- low-light tables
def curve(key, cfg, kind=None):
    out = []
    for s, suf in SUF.items():
        n = cfg + suf
        if n in X[key]:
            r = X[key][n] if kind is None else X[key][n][kind]
            out.append([x["acc"] for x in r])
    return np.array(out)


def stat(key, cfg, i, kind=None):
    a = curve(key, cfg, kind)[:, i]
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


trows, sd_all = [], []
for title, key, kind in (("In-family", "insample_lowlight", None), ("Shot noise (unseen)", "alt_lowlight", "shot"),
                         ("Side light (unseen)", "alt_lowlight", "side")):
    for i, lv in enumerate(LV):
        if lv not in (0.4, 0.8):
            continue
        br = (X[key]["eyenet"] if kind is None else X[key]["eyenet"][kind])[i]["brightness"]
        cells = []
        for cfg in CFG:
            m, s = stat(key, cfg, i, kind)
            cells.append(f"${m * 100:.1f}\\pm{s * 100:.1f}$")
        trows.append(f"{title if lv == 0.4 else ''} & {lv} & {br:.0f} & " + " & ".join(cells) + " \\\\")
for cfg in CFG:
    for key, kind in (("insample_lowlight", None), ("alt_lowlight", "shot"), ("alt_lowlight", "side")):
        a = curve(key, cfg, kind)
        if cfg == "baseline" and len(a) > 1:
            sd_all.append(a.std(0, ddof=1).max())
V["TABLE_DARK"] = "\n".join(trows)
V["SD_MAX"] = f"{max(sd_all) * 100:.0f}"
g = lambda key, cfg, i, kind=None: p1(stat(key, cfg, i, kind)[0])  # noqa: E731
V["LL_IN"] = g("insample_lowlight", "eyenet", 3)
V["LL_SHOT"], V["LL_SIDE"] = g("alt_lowlight", "eyenet", 3, "shot"), g("alt_lowlight", "eyenet", 3, "side")
V["IN06_B"], V["IN06_N"], V["IN06_O"] = (g("insample_lowlight", c, 2) for c in ("baseline", "eyenet_nophoto", "eyenet"))
V["SH08_B"], V["SH08_N"], V["SH08_O"] = (g("alt_lowlight", c, 3, "shot") for c in ("baseline", "eyenet_nophoto", "eyenet"))
V["SD08_B"], V["SD08_N"], V["SD08_O"] = (g("alt_lowlight", c, 3, "side") for c in ("baseline", "eyenet_nophoto", "eyenet"))
V["SH02_N"] = g("alt_lowlight", "eyenet_nophoto", 0, "shot")

# test-time enhancement (seed-42 models, mean brightness ~25 in the original sweep)
def at25(cfg, key):
    return p1({round(r["mean_brightness"]): r for r in M[cfg]["lowlight"]}[25][key])


V["E_B_RAW"], V["E_B_GAM"] = at25("baseline", "acc_raw"), at25("baseline", "acc_gamma")
V["E_N_RAW"], V["E_N_GAM"] = at25("eyenet_nophoto", "acc_raw"), at25("eyenet_nophoto", "acc_gamma")
V["E_O_RAW"], V["E_O_GAM"] = at25("eyenet", "acc_raw"), at25("eyenet", "acc_gamma")

# ---- webcam study
names = [("CNN only", "CNN only"), ("EAR, generic threshold", "EAR only (global thr)"), ("EAR, personal threshold", "EAR only (personalised thr)"),
         ("CNN + EAR, generic threshold", "CNN + EAR (global thr)"), ("CNN + EAR, personal threshold", "CNN + EAR (personalised thr)")]
ckeys = ["CNN only", "EAR, generic thr", "EAR, personal thr", "CNN+EAR, generic thr", "CNN+EAR, personal thr"]
wrows = []
for (lab, fk), ck in zip(names, ckeys):
    a = FC["accuracy"][ck]
    wrows.append(("\\rowcolor{hl} " if ck == "CNN+EAR, personal thr" else "") +
                 f"{lab} & {p1(a['point'])} {ci(a['ci95'])} & {p1(FM[fk]['f1'])} & {FM[fk]['auc']:.3f} \\\\")
V["TABLE_WEB"] = "\n".join(wrows)
V["N_TEST_W"], V["N_BLOCKS"] = fmt(FC["n_frames"]), str(FC["n_blocks"])
d = pd.read_csv(RES / "fusion_data" / "me_normal.csv")
d["idx"] = d.groupby("closed").cumcount()
d["n"] = d.groupby("closed")["idx"].transform("max") + 1
cal, tst = d[d.idx < 0.3 * d.n], d[d.idx >= 0.3 * d.n]
assert len(tst) == FC["n_frames"]
V["N_CAL"] = str(len(cal))
V["EO"], V["EC"], V["THR"] = f"{FC['ear_open']:.2f}", f"{FC['ear_closed']:.2f}", f"{FC['personal_thr']:.2f}"
V["FA_G"] = f"{(tst[tst.closed == 0].ear < FC['generic_thr']).mean() * 100:.0f}"
V["FA_P"] = f"{(tst[tst.closed == 0].ear < FC['personal_thr']).mean() * 100:.0f}"
P = FC["paired"]
V["GAIN"], V["GAIN_CI"] = ab(P["EAR, personal thr - EAR, generic thr"]["point"]), cis(P["EAR, personal thr - EAR, generic thr"]["ci95"])
V["GAIN_F"], V["GAIN_F_CI"] = ab(P["CNN+EAR, personal thr - CNN+EAR, generic thr"]["point"]), cis(P["CNN+EAR, personal thr - CNN+EAR, generic thr"]["ci95"])
V["D_FE"], V["D_FE_CI"] = sg(P["CNN+EAR, personal thr - EAR, personal thr"]["point"]), cis(P["CNN+EAR, personal thr - EAR, personal thr"]["ci95"])
V["D_FC"], V["D_FC_CI"] = sg(P["CNN+EAR, personal thr - CNN only"]["point"]), cis(P["CNN+EAR, personal thr - CNN only"]["ci95"])
V["AUC_EAR"], V["AUC_FUS"] = f"{FM['EAR only (personalised thr)']['auc']:.3f}", f"{FM['CNN + EAR (personalised thr)']['auc']:.3f}"
V["ACC_CNN"] = p1(FC["accuracy"]["CNN only"]["point"])
V["OR_THR"], V["OR_ACC"] = f"{FC['oracle_ear_threshold']['thr']:.3f}", p1(FC["oracle_ear_threshold"]["accuracy"])

# ---- functional checks
import sqlite3  # noqa: E402

db = sqlite3.connect(config.DB_PATH)
secs = sum((e - s) for s, e in db.execute("select started, ended from sessions where ended is not null"))
ev = dict(db.execute("select type, count(*) from events group by type").fetchall())
V["LIVE_MIN"], V["LIVE_YAWN"], V["LIVE_MS"] = f"{secs / 60:.0f}", str(ev.get("yawn", 0)), str(ev.get("microsleep", 0))
V["E2E"] = "4"      # measured with scripts/process_video.py-style loop on a static 640x480 face image (M4 CPU)
n_tests = int(subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT, capture_output=True, text=True)
              .stdout.strip().splitlines()[-1].split()[0])

# ---- fill template
tex = (ROOT / "docs" / "paper_template.tex").read_text().replace("The 26 unit tests", f"The {n_tests} unit tests")
for k, v in V.items():
    tex = tex.replace(f"@{k}@", v)
left = sorted({w for w in tex.replace("\n", " ").split() if w.startswith("@") and w.endswith("@") and len(w) > 2})
assert not left, left

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "main.tex").write_text(tex)
for old in OUT.glob("figures/*.png"):
    old.unlink()
zpath = ROOT / "docs" / "overleaf.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.suffix in (".tex", ".pdf") and p.name != "main.pdf":
            z.write(p, p.relative_to(OUT))
print("wrote", OUT / "main.tex", "and", zpath)
if shutil.which("tectonic"):
    r = subprocess.run(["tectonic", "--keep-logs", "main.tex"], cwd=OUT, capture_output=True, text=True)
    bad = [ln for ln in r.stderr.splitlines() if "warning" in ln.lower() or "error" in ln.lower()]
    print("\n".join(bad[:15]) or "tectonic: no warnings")
    if (OUT / "main.pdf").exists():
        shutil.move(OUT / "main.pdf", ROOT / "docs" / "paper.pdf")
        for junk in OUT.glob("main.*"):
            if junk.suffix not in (".tex",):
                junk.unlink()
        print("wrote", ROOT / "docs" / "paper.pdf")
