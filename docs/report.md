> **Note.** The submission-ready paper (multi-seed results, confidence intervals, out-of-family low-light tests) is `docs/paper.pdf`; where this
> project report and the paper differ, the paper is authoritative.

# Driver Drowsiness Detection Using a CNN, Eye/Mouth Aspect Ratios and Personalised Thresholds

*Final-year project report. All numbers below are produced by the scripts in this repository
(`results/metrics.json`, `results/tables.md`); nothing is copied from the reference project.*

## 1. Abstract

Drowsy driving is a major cause of road accidents. This project builds a real-time, webcam-based drowsiness
monitor in Python. A small convolutional neural network (EyeNet, 0.21 M parameters) classifies eye crops as
open or closed; MediaPipe Face Mesh supplies eye and mouth landmarks from which the Eye Aspect Ratio (EAR)
and Mouth Aspect Ratio (MAR) are computed. The CNN and EAR evidence are fused and fed to a time-based monitor
(PERCLOS, micro-sleeps, blink rate, yawns) that raises warnings and alarms. Three features go beyond the
open-source reference implementation: **personalised thresholds** from a 12-second calibration, **low-light
robustness** (enhancement plus exposure augmentation), and **yawning detection**. On six held-out MRL subjects the
CNN reaches **96.7–98.1 % accuracy**; under simulated darkness (mean brightness 25/255) the baseline model
falls to **53 %** while the low-light-augmented EyeNet keeps **96 %**. A Streamlit dashboard provides live
monitoring, calibration, alert logging and detection history.

## 2. Background and reference implementation

The starting point was [Kunalmandhan/Driver-Drowsiness-Detection](https://github.com/Kunalmandhan/Driver-Drowsiness-Detection):
a 3-conv-layer Keras CNN trained on the MRL Eye Dataset, MediaPipe eye crops, a 15-frame average and a frame
counter, plus a Streamlit page. Review of that repository found:

* Weights are included (`models/lightweight_model.h5`); the dataset is **not** (MRL must be downloaded separately).
* Training used a random `validation_split` over a folder of images, so images of the same person can fall in
  both train and validation, overstating accuracy.
* Thresholds are fixed constants (ratio > 0.45, score > 15) and are frame-rate dependent; there is no yawning, no
  low-light handling, no persistence and no tests.
* It pins TensorFlow 2.16 / Python 3.12 and uses the `mp.solutions` API.

The present project re-implements the pipeline in PyTorch with a clean structure and addresses each point.

## 3. Objectives

1. Train an open/closed eye CNN with an honest, subject-independent evaluation.
2. Real-time detection with a webcam using OpenCV and MediaPipe.
3. Add personalised eye thresholds, yawning detection and low-light support.
4. Build a Streamlit dashboard with live alerts and detection history.
5. Compare CNN-only, EAR-only and CNN + EAR detection.

## 4. System architecture

![Architecture](architecture.png)

![Training pipeline](training_pipeline.png)

**Per-frame pipeline** (`src/drowsy/engine.py`): measure frame brightness; if below 70/255 apply an adaptive gamma
lift and CLAHE on the luminance channel; run Face Mesh; compute EAR (mean of both eyes) and MAR; crop both
eyes, resize to 64×64 grayscale and classify with EyeNet; convert EAR to P(closed) with a logistic centred on the
user's threshold; fuse `p = w·p_CNN + (1−w)·p_EAR` (w = 0.5 by default; either source alone if the other is missing).

**Drowsiness monitor** (`monitor.py`) is time-based, so behaviour is independent of the frame rate:

| Signal | Definition | Effect |
|---|---|---|
| Micro-sleep | continuous eye closure ≥ 1.2 s (adjustable) | ALERT + alarm |
| PERCLOS | fraction of the last 30 s with eyes closed | ≥ 15 % warning, ≥ 30 % alert |
| Blink | closure of 0.04–0.5 s | counted, never alerts |
| Yawn | MAR above the personal threshold for ≥ 1 s | WARNING; ≥ 3 in 10 min also warns |
| No face | no landmarks for ≥ 3 s | WARNING |
| Fatigue score | 0.6·PERCLOS + 0.25·closure + 0.15·yawns, scaled to 0–100 | dashboard gauge |

**Personalised calibration** (`calibration.py`): 8 s eyes open and 4 s eyes closed. The open level is the median
EAR after discarding blink frames; the threshold is 40 % of the way from the closed level to the open level
(75 % of the open level if the closed phase is skipped). The yawn threshold is three times the user's resting MAR
(never below 0.48). Profiles are JSON files in `profiles/`.

## 5. Dataset

MRL Eye Dataset: 84,898 near-infrared eye images (41,946 closed, 42,952 open) from 37 subjects, recorded with three
sensors, with and without glasses, with reflection levels none/low/high and good/bad lighting. Labels and
conditions come from the filename. The data was verified before use: every file's eye-state field matches its
folder; all images are grayscale, 65–150 px.

**Split by person**: 25 subjects train (55,330 images), 6 validation (6,715), 6 test (22,853; subjects 5, 14, 18,
26, 30, 36; fixed seed 42, stored in `data/processed/splits.json`). No subject appears in two splits.

## 6. Models and training

| Model | Description | Params |
|---|---|---|
| Baseline (Kunalmandhan's CNN) | the architecture of [Kunalmandhan/Driver-Drowsiness-Detection](https://github.com/Kunalmandhan/Driver-Drowsiness-Detection) (3 × conv+pool, dense 64, dropout 0.5) re-implemented in PyTorch, grayscale 64×64 | 170,946 |
| EyeNet | 4 double-conv blocks with BatchNorm, global average pooling, per-image standardisation, dropout 0.3 | 210,834 |

Training: AdamW, one-cycle learning rate (max 3e-3), batch 256, 15 epochs, label smoothing 0.05, best validation loss
checkpoint, on an Apple M-series GPU (MPS); 4.5–11.5 minutes per model. Three runs form an ablation:

1. **Baseline**, geometric augmentation only (as in the reference).
2. **EyeNet, geometric only.**
3. **EyeNet + photometric augmentation (ours):** random exposure gain 0.15–1.3, gamma 0.7–2.0, contrast, blur and
   brightness-dependent sensor noise, applied on the GPU per batch.

## 7. Results

All results are on the six held-out test subjects (22,853 images). "Closed" is the positive class, because missing
a closed eye is the costly error.

### 7.1 Eye-state classification

| Model | Accuracy | Precision (closed) | Recall (closed) | F1 (closed) | AUC | CPU ms / frame (2 eyes) |
|---|---|---|---|---|---|---|
| Baseline (Kunalmandhan's CNN) | 0.9674 | 0.9596 | 0.9733 | 0.9664 | 0.9950 | 1.8 |
| EyeNet, geometric aug. only | **0.9806** | 0.9731 | 0.9870 | 0.9800 | 0.9979 | 5.7 |
| EyeNet + photometric aug. (ours) | 0.9672 | 0.9547 | 0.9784 | 0.9664 | 0.9949 | 8.8 |

![ROC](../results/figures/roc.png)
![Confusion matrices](../results/figures/confusion.png)

On clean, in-distribution data the better architecture is worth +1.3 points; photometric augmentation costs
about the same amount (a harder training task), bringing EyeNet back to baseline level. This is the price paid for
the robustness in §7.3. All three models run in under 10 ms per frame on CPU, far below the ~33 ms frame budget.

### 7.2 Breakdown by recording condition (final model: EyeNet + photometric aug.)

Full table in `results/tables.md`. Weak spots (accuracy): **glasses 92.2 %**
(vs 98.5 % without), **high reflections 89.4 %** (vs 97.9 % none), bad lighting 95.9 %, good lighting 98.2 %.
Glasses and reflections are the dominant failure sources, which is expected because glare hides the lid.

![Per condition](../results/figures/per_condition.png)

### 7.3 Low-light robustness

Test images were darkened synthetically (reduced exposure, gamma lift of shadows, added noise; `lowlight.darken_np`).
Accuracy by mean image brightness (0–255):

| Brightness | Baseline raw / gamma | EyeNet geo-only raw / gamma | EyeNet + photometric aug. raw / gamma |
|---|---|---|---|
| 88 | 0.967 / 0.947 | 0.981 / 0.980 | 0.967 / 0.965 |
| 61 | 0.952 / 0.938 | 0.957 / 0.958 | 0.968 / 0.964 |
| 41 | 0.713 / 0.921 | 0.704 / 0.719 | 0.966 / 0.961 |
| 25 | 0.534 / 0.871 | 0.549 / 0.550 | **0.963** / 0.946 |
| 13 | 0.519 / 0.701 | 0.481 / 0.482 | **0.937** / 0.918 |
| 8 | 0.519 / 0.545 | 0.481 / 0.481 | **0.886** / 0.883 |

(gamma+CLAHE columns and a figure are in `results/tables.md` and `results/figures/lowlight.png`.)

![Low light](../results/figures/lowlight.png)

Findings:

* Models trained only on well-exposed images **collapse to chance (~50 %) in the dark**, including the reference
  architecture; this confirms low light is a real weakness of the reference design.
* Gamma lift rescues the shallow baseline (53 % → 87 % at brightness 25) but does **not** rescue EyeNet without
  photometric augmentation, whose per-image standardisation amplifies noise.
* **Photometric training augmentation is the effective fix**: 96 % at brightness 25, 89 % at brightness 8, with no test-time enhancement
  needed. For this model enhancement is neutral-to-slightly-negative (−1 to −2 points) at the *crop* level, so the
  engine applies enhancement to the **whole frame** only (to keep Face Mesh tracking) and not to the crops
  (`crop_clahe=False`).
* Caveat: the darkening is a simulation applied to infrared crops, not real night footage.

### 7.4 End-to-end check

On a real photograph (public-domain skimage `astronaut` image) Face Mesh found the face both at normal brightness (EAR 0.331)
and after darkening to mean brightness 25 with enhancement on (EAR 0.310), i.e. landmarks stay usable once
the frame is lifted. A synthetic video (eyes open, a 0.2 s blink, 3 s open, 3 s eyes painted closed) produced exactly one
micro-sleep alert after 1.2 s of closure and none for the blink (`scripts/process_video.py`). The eye-painting is a crude
simulation, so this validates the **pipeline logic**, not accuracy on real drivers.

### 7.5 CNN-only vs CNN + EAR, global vs personalised threshold

EAR needs whole-face landmarks and MRL has only eye crops, so this comparison uses face footage recorded with
a guided protocol (`scripts/collect_fusion_data.py` or the dashboard's *Record eval data* tab): 15 s eyes open
(natural blinking) then 8 s eyes closed, twice, per setup (normal light, dimmed light; with and without glasses).
Ground truth comes from the instruction, and the 1.5 s transition before each segment is discarded. Five detectors are
scored: CNN only, EAR only (global threshold 0.21), EAR only (personalised), CNN + EAR (global) and CNN + EAR
(personalised). The personalised threshold is calibrated on the first 30 % of each subject's normal-light frames and
all methods are scored on the remaining 70 %.

<!-- FUSION_RESULTS_START -->
Recordings used: `me_normal` (guided protocol, own webcam; first 30 % of each subject's normal-light frames calibrate the personalised threshold, the remaining 70 % are scored).

### overall  (n=965)

| Method | Accuracy | Precision | Recall (closed) | F1 | AUC |
|---|---|---|---|---|---|
| CNN only | 0.824 | 0.703 | 0.854 | 0.772 | 0.902 |
| EAR only (global thr) | 0.758 | 0.608 | 0.854 | 0.710 | 0.922 |
| EAR only (personalised thr) | 0.856 | 0.763 | 0.851 | 0.805 | 0.922 |
| CNN + EAR (global thr) | 0.785 | 0.645 | 0.854 | 0.735 | 0.905 |
| CNN + EAR (personalised thr) | 0.855 | 0.761 | 0.851 | 0.803 | 0.931 |

### condition=normal  (n=965)

| Method | Accuracy | Precision | Recall (closed) | F1 | AUC |
|---|---|---|---|---|---|
| CNN only | 0.824 | 0.703 | 0.854 | 0.772 | 0.902 |
| EAR only (global thr) | 0.758 | 0.608 | 0.854 | 0.710 | 0.922 |
| EAR only (personalised thr) | 0.856 | 0.763 | 0.851 | 0.805 | 0.922 |
| CNN + EAR (global thr) | 0.785 | 0.645 | 0.854 | 0.735 | 0.905 |
| CNN + EAR (personalised thr) | 0.855 | 0.761 | 0.851 | 0.803 | 0.931 |

![CNN vs EAR](../results/figures/fusion.png)

Best overall F1 on this data: **EAR only (personalised thr)** (0.805). These numbers come from a small number of recordings of the author's own face and are therefore indicative, not a population estimate.
<!-- FUSION_RESULTS_END -->

**How to read this result.** (Written by hand; it stays when the table above is regenerated. Update it after new recordings.)

* **Personalisation helps clearly.** With the same detector, replacing the global EAR threshold (0.21) by the
  calibrated one raised accuracy from 0.758 to 0.856 for EAR-only (+9.8 points) and from 0.785 to 0.855 for
  CNN + EAR (+7.0 points), mainly by removing false "closed" calls (precision 0.61 → 0.76). The fixed threshold
  was not suited to this user's eyes, which is exactly the case calibration is meant to fix.
* **Fusion did not clearly beat personalised EAR here.** Accuracy and F1 are equal within noise (0.855 vs 0.856;
  0.803 vs 0.805). Fusion has the best AUC (0.931 vs 0.922), i.e. a slightly better ranking of closed vs open
  frames, but that is a small difference on one recording and should not be presented as a proven improvement.
* **CNN-only was the weakest ranker** (AUC 0.902). This is expected: it was trained on infrared eye close-ups from
  the MRL dataset and is being applied to visible-light webcam crops (domain gap), so it is the evidence least
  suited to this camera. Fusing it with EAR still did no harm once the threshold was personalised.
* **Label noise caps precision.** Frames in the "eyes open" segment include natural blinks, during which the eye
  really is closed but the protocol label says open, so some "false alarms" are correct detections.
* **Limits of this evidence.** One person, one session, normal lighting, 965 test frames from consecutive video
  (strongly correlated, so the effective sample is much smaller). Low-light and glasses/no-glasses recordings are
  still to be done; no conclusion about fusion in the dark is drawn from this table.


## 8. Dashboard

`streamlit run app/dashboard.py` offers: webcam or uploaded-video input; method switch (CNN / EAR / fusion);
calibration wizard with profile save/load; sliders for EAR, MAR, micro-sleep and PERCLOS limits; low-light
toggle; live video with state banner, EAR/MAR/PERCLOS/yawn metrics, a rolling fatigue chart and event feed;
audible alarm; a **History** tab (sessions table, per-session charts, event log from SQLite); and a **Model results** tab.
Camera handling (`camera.py`) opens AVFoundation/V4L2/DirectShow devices, warms up exposure and returns an actionable
permission message on failure; a **Test camera** button reports resolution, brightness and whether a face is found.
The idle, camera-test, live-monitoring and recording paths were verified headlessly with Streamlit's `AppTest` using a
simulated camera (a looped video clip standing in for the webcam). They have **not** yet been exercised with a physical camera (the development sandbox had no camera permission), so
real-camera behaviour is unverified until the user runs it.

## 9. Testing

29 pytest tests cover EAR/MAR geometry, the monitor state machine (blinks vs micro-sleeps, frame-rate
independence, yawns, no-face), calibration, fusion, filename parsing, subject-disjoint splits, model shapes,
augmentation and low-light utilities, and the engine on a faceless frame.

## 10. Limitations and future work

* **Domain gap.** Training data is near-infrared eye close-ups; a visible-light webcam differs. Photometric
  augmentation and EAR fusion mitigate this, but accuracy on real webcam footage must be measured (§7.5).
* Glasses and strong reflections lower accuracy (92 % and 89 %).
* Low-light evaluation is synthetic; real night-time visible-light footage will have more noise and motion blur.
  Real night driving needs an IR camera.
* Head pose (looking down) is not modelled; PERCLOS may misfire when a driver glances at the dashboard.
* Future work: temporal model (LSTM/TCN over EAR + CNN features), head-pose and gaze cues, IR camera support,
  on-device deployment (ONNX/TFLite), and a user study with consented, recorded sessions.

## 11. Reproducing the results

```bash
pip install -r requirements.txt
python scripts/train.py --arch eyenet   --name eyenet
python scripts/train.py --arch eyenet   --name eyenet_nophoto --no-photometric
python scripts/train.py --arch baseline --name baseline --no-photometric
python scripts/evaluate.py
python -m pytest -q
```

## 12. References

1. Soukupová, T., Čech, J. *Real-Time Eye Blink Detection using Facial Landmarks.* CVWW 2016 (EAR).
2. *MRL Eye Dataset*, Media Research Lab, VŠB-TU Ostrava. http://mrl.cs.vsb.cz/eyedataset
3. Lugaresi, C. et al. *MediaPipe: A Framework for Building Perception Pipelines.* arXiv:1906.08172.
4. Dinges, D., Grace, R. *PERCLOS: A valid psychophysiological measure of alertness.* FHWA, 1998.
5. Kunalmandhan. *Driver-Drowsiness-Detection* (reference implementation). https://github.com/Kunalmandhan/Driver-Drowsiness-Detection
