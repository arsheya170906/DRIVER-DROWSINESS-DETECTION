# Driver Drowsiness Detection: CNN + EAR with personalised thresholds

A final-year project that extends the open-source reference implementation
[Kunalmandhan/Driver-Drowsiness-Detection](https://github.com/Kunalmandhan/Driver-Drowsiness-Detection)
into a complete, reproducible system: training pipeline, real-time detector, Streamlit dashboard,
evaluation and documentation.

## What is new compared with the reference repo

| Area | Reference repo | This project |
|---|---|---|
| Train/test protocol | random 80/20 split of a folder (same person in both) | **subject-independent** split of the 37 MRL subjects (25 train / 6 val / 6 test) |
| Model | 3-layer CNN, geometric augmentation | baseline re-implementation **and** EyeNet (BatchNorm, GAP, 0.21 M params) with exposure / gamma / blur / noise augmentation |
| Eye-closure decision | CNN only | **CNN + EAR fusion**; CNN-only / EAR-only / fusion selectable and compared |
| Thresholds | fixed constants | **personalised**: 12 s calibration measures your own EAR/MAR range |
| Low light | none | brightness detection, gamma + CLAHE enhancement, low-light augmentation, **low-light benchmark** |
| Yawning | none | MAR from inner-lip landmarks, sustained-opening test, yawn counter |
| Drowsiness logic | frame counter | time-based **PERCLOS**, micro-sleep, blink rate, yawn count, OK/WARNING/DROWSY state machine |
| Dashboard | live metrics | + calibration wizard, method switch, alert log, **SQLite history**, results tab |
| Quality | none | 29 unit tests, scripted evaluation, report + diagrams |

The research paper (IEEEtran, 6 pages) is [docs/paper.pdf](docs/paper.pdf); the Overleaf project is [docs/overleaf.zip](docs/overleaf.zip) (upload via *New Project → Upload Project*). Every number in it is filled from `results/*.json` by `scripts/make_latex.py` from the text in `docs/paper_template.tex`. See [docs/report.md](docs/report.md) for the full report and [results/tables.md](results/tables.md) for numbers.

## Quick start

Requires Python 3.11 (MediaPipe 0.10.21 and PyTorch wheels).

```bash
python3.11 -m venv .venv && source .venv/bin/activate      # or: uv venv --python 3.11 .venv
pip install -r requirements.txt
```

**Data.** The MRL Eye Dataset is not redistributed. Download it (Kaggle "MRL Eye Dataset" or
<http://mrl.cs.vsb.cz/eyedataset>) and unzip it so the PNGs are anywhere under `data/mrl/` (the default location), or set
`MRL_DATASET_DIR=/path/to/folder`. Filenames must keep the original MRL format
(`s0001_00123_0_0_1_0_0_01.png`); subject and condition labels are read from them.

```bash
# 1. train (≈8 min each on an Apple M-series GPU; builds data/processed/ cache on first run)
python scripts/train.py --arch eyenet   --name eyenet
python scripts/train.py --arch eyenet   --name eyenet_nophoto --no-photometric   # ablation
python scripts/train.py --arch baseline --name baseline --no-photometric         # Kunalmandhan's reference CNN (credited as the baseline)

# 2. evaluate on held-out subjects -> results/metrics.json, tables.md, figures/
python scripts/evaluate.py

# 3a. real-time window (webcam)          3b. dashboard
python scripts/run_realtime.py --calibrate --name me      streamlit run app/dashboard.py
python scripts/run_realtime.py --profile me --mode fusion
```

macOS: allow camera access for your terminal (System Settings → Privacy & Security → Camera).

## Comparing CNN-only vs CNN + EAR on your own face

The MRL dataset contains eye crops only, so EAR (which needs whole-face landmarks) cannot be computed on it.
The comparison therefore uses face data you record. Raw frames are never stored, only per-frame numbers
(EAR, CNN probability, brightness, label).

```bash
# one subject name per setup; run each twice if you wear glasses (me_glasses / me_noglasses)
python scripts/collect_fusion_data.py webcam --subject me_noglasses --condition normal   # ~50 s guided protocol
python scripts/collect_fusion_data.py webcam --subject me_noglasses --condition dim      # dim the lights first
python scripts/collect_fusion_data.py webcam --subject me_glasses   --condition normal
python scripts/collect_fusion_data.py webcam --subject me_glasses   --condition dim
python scripts/eval_fusion.py        # -> results/fusion_tables.md, figures/fusion.png
python scripts/update_report.py      # inserts the table + figure into docs/report.md
```

The same protocol is available in the dashboard under **Record eval data**. Follow the on-screen text: eyes open
and blinking naturally for 15 s, then eyes closed for 8 s, twice.

## Project layout

```
src/drowsy/      library: data, augment, model, train, evaluate, features (EAR/MAR), calibration,
                 lowlight, fusion, monitor, engine, history, alarm
scripts/         train.py, evaluate.py, run_realtime.py, collect_fusion_data.py, eval_fusion.py, make_diagrams.py
app/dashboard.py Streamlit dashboard
tests/           pytest suite (python -m pytest -q)
models/          trained checkpoints (.pt)       results/   metrics, tables, figures
profiles/        personal calibration profiles   logs/      training log, history.db
docs/            report.md, architecture.png, training_pipeline.png
```

## Limitations

* Educational prototype, not a certified safety device; do not rely on it while driving.
* MRL images are near-infrared eye close-ups; a webcam in visible light is a different domain. Augmentation and
  EAR fusion mitigate this, but accuracy on your webcam must be measured (see above), not assumed from MRL numbers.
* Visible-light low-light performance is limited by sensor noise; true night driving needs an IR camera.

## Reproducing the paper's numbers

```bash
# three training seeds per configuration (the person-level split stays fixed)
for s in 1 2; do
  python scripts/train.py --arch baseline --name baseline_s$s --no-photometric --seed $s
  python scripts/train.py --arch eyenet   --name eyenet_nophoto_s$s --no-photometric --seed $s
  python scripts/train.py --arch eyenet   --name eyenet_s$s --seed $s
done
python scripts/evaluate.py            # seed-42 tables, per-condition results, enhancement ablation
python scripts/evaluate_extra.py      # multi-seed mean±std, subject bootstrap CIs, out-of-family low-light tests
python scripts/eval_fusion.py         # webcam comparison (needs results/fusion_data/*.csv)
python scripts/eval_fusion_ci.py      # block-bootstrap CIs for the webcam comparison
python scripts/make_figures.py && python scripts/make_latex.py   # figures, main.tex, overleaf.zip, paper.pdf
```
`make_latex.py` compiles the PDF if [tectonic](https://tectonic-typesetting.github.io/) is installed (`brew install tectonic`).
