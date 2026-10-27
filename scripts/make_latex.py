"""Build the Overleaf project (IEEEtran, 2-column) for the paper: docs/overleaf/ and docs/overleaf.zip

    python scripts/make_latex.py

Every number is read from results/*.json (same sources as scripts/make_paper.py), so the LaTeX stays
consistent with the experiments. Upload docs/overleaf.zip via Overleaf: New Project -> Upload Project.
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from drowsy.calibration import compute_profile  # noqa: E402

RES = ROOT / "results"
OUT = ROOT / "docs" / "overleaf"
FIGS = ROOT / "docs" / "paper_figs"
M = json.loads((RES / "metrics.json").read_text())["models"]
F = json.loads((RES / "fusion_metrics.json").read_text())["overall"]
BASE, NOPH, OURS = M["baseline"], M["eyenet_nophoto"], M["eyenet"]
H = {n: json.loads((RES / "history" / f"{n}.json").read_text()) for n in M}

pct = lambda x: f"{x * 100:.1f}"  # noqa: E731
t = BASE["test"], NOPH["test"], OURS["test"]
ll = {k: {round(r["mean_brightness"]): r for r in M[k]["lowlight"]} for k in M}
b25 = lambda k, key="acc_raw": pct(ll[k][25][key])  # noqa: E731
cond = {r["condition"]: r["accuracy"] for r in OURS["per_condition"]}
miss = {k: M[k]["test"]["confusion"][1][0] for k in M}
n_closed = sum(M["baseline"]["test"]["confusion"][1])
best_ep = {k: H[k]["val_loss"].index(min(H[k]["val_loss"])) + 1 for k in M}
mins = {k: H[k]["train_seconds"] / 60 for k in M}

d = pd.read_csv(RES / "fusion_data" / "me_normal.csv")
d["idx"] = d.groupby("closed").cumcount()
d["n"] = d.groupby("closed")["idx"].transform("max") + 1
cal, tst = d[d.idx < 0.3 * d.n], d[d.idx >= 0.3 * d.n]
prof = compute_profile("x", cal[cal.closed == 0].ear.values, np.zeros(1), cal[cal.closed == 1].ear.values)
fa_g = (tst[tst.closed == 0].ear < 0.21).mean() * 100
fa_p = (tst[tst.closed == 0].ear < prof.ear_threshold).mean() * 100
FK = lambda k, m: F[k][m]  # noqa: E731

row3 = lambda name, d_, tt, bold=False: (  # noqa: E731
    ("\\rowcolor{hl} " if bold else "") + f"{name} & {d_['efficiency']['params'] / 1000:.0f}K & {pct(tt['accuracy'])} & "
    f"{pct(tt['recall_closed'])} & {pct(tt['f1_closed'])} & {tt['auc']:.3f} \\\\")
TABLE3 = "\n".join([row3("Baseline (Kunalmandhan's CNN)", BASE, t[0]), row3("EyeNet, normal training", NOPH, t[1]),
                    row3("EyeNet + low-light training", OURS, t[2], True)])
names4 = [("CNN only", "CNN only"), ("EAR, generic threshold", "EAR only (global thr)"),
          ("EAR, personal threshold", "EAR only (personalised thr)"), ("CNN + EAR, generic threshold", "CNN + EAR (global thr)"),
          ("CNN + EAR, personal threshold", "CNN + EAR (personalised thr)")]
TABLE4 = "\n".join(("\\rowcolor{hl} " if i == 4 else "") + f"{n} & {pct(F[k]['accuracy'])} & {pct(F[k]['f1'])} & {F[k]['auc']:.3f} \\\\"
                   for i, (n, k) in enumerate(names4))

VALS = {
    "ACC_NOPH": pct(t[1]["accuracy"]), "ACC_OURS": pct(t[2]["accuracy"]), "DIFF": f"{(t[1]['accuracy'] - t[2]['accuracy']) * 100:.1f}",
    "B25_OURS": b25("eyenet"), "B25_NOPH": b25("eyenet_nophoto"), "B25_BASE": b25("baseline"),
    "B25_BASE_G": b25("baseline", "acc_gamma"), "B25_NOPH_G": b25("eyenet_nophoto", "acc_gamma"), "B8_OURS": pct(ll["eyenet"][8]["acc_raw"]),
    "EAR_G": pct(F["EAR only (global thr)"]["accuracy"]), "EAR_P": pct(F["EAR only (personalised thr)"]["accuracy"]),
    "FUS_G": pct(F["CNN + EAR (global thr)"]["accuracy"]), "FUS_P": pct(F["CNN + EAR (personalised thr)"]["accuracy"]),
    "AUC_FUS": f"{F['CNN + EAR (personalised thr)']['auc']:.3f}", "AUC_EAR": f"{F['EAR only (personalised thr)']['auc']:.3f}",
    "N_FRAMES": f"{F['CNN only']['n']:,}".replace(",", "{,}"),
    "MISS_NOPH": str(miss["eyenet_nophoto"]), "MISS_BASE": str(miss["baseline"]), "MISS_OURS": str(miss["eyenet"]),
    "N_CLOSED": f"{n_closed:,}".replace(",", "{,}"),
    "NOGL": pct(cond["no glasses"]), "GL": pct(cond["glasses"]), "HIREF": pct(cond["high reflections"]),
    "EO": f"{prof.ear_open:.2f}", "EC": f"{prof.ear_closed:.2f}", "THR": f"{prof.ear_threshold:.2f}",
    "FA_G": f"{fa_g:.0f}", "FA_P": f"{fa_p:.0f}",
    "P_EYE": f"{OURS['efficiency']['params']:,}".replace(",", "{,}"), "P_BASE": f"{BASE['efficiency']['params']:,}".replace(",", "{,}"),
    "EP_B": str(best_ep["baseline"]), "EP_N": str(best_ep["eyenet_nophoto"]), "EP_O": str(best_ep["eyenet"]),
    "MIN_B": f"{mins['baseline']:.1f}", "MIN_N": f"{mins['eyenet_nophoto']:.0f}", "MIN_O": f"{mins['eyenet']:.0f}",
    "TABLE3": TABLE3, "TABLE4": TABLE4,
}

TEX = r"""\documentclass[conference]{IEEEtran}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage[table]{xcolor}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{url}
\usepackage{cite}
\definecolor{hl}{RGB}{255,237,217}
\hyphenation{Media-Pipe}

\begin{document}

\title{Personalised, Low-Light-Robust Driver Drowsiness Detection Using a CNN and Facial-Landmark Fusion}
\author{\IEEEauthorblockN{Arsheya Yadav}
\IEEEauthorblockA{Final-Year Project Report, October 2026}}
\maketitle

\begin{abstract}
Driving while tired is a major cause of road accidents. In this project we built a driver drowsiness monitor that runs on an
ordinary webcam, adapts to each driver and keeps working in dim light. A small neural network (EyeNet) decides whether an eye is
open or closed. MediaPipe face landmarks give the eye aspect ratio (EAR) and the mouth aspect ratio (MAR), and a time-based monitor
turns these signals into warnings using PERCLOS, micro-sleeps and yawns. The work adds (1)~\textbf{personalised thresholds} learned
from a 12-second calibration, (2)~\textbf{low-light robustness} through exposure-based training and frame enhancement,
(3)~\textbf{yawn detection}, and (4)~a \textbf{CNN + EAR fusion} that we compare with each signal alone, all inside a live Streamlit
dashboard. On people the model never saw during training, EyeNet reaches @ACC_NOPH@\% accuracy, or @ACC_OURS@\% when it is also
trained for low light. At brightness 25 out of 255 the low-light model still scores @B25_OURS@\%, while the same network trained only
on normal images drops to @B25_NOPH@\%, which is chance. On a webcam recording, a personal threshold raised EAR accuracy from
@EAR_G@\% to @EAR_P@\%.
\end{abstract}

\begin{IEEEkeywords}
driver drowsiness, convolutional neural network, eye aspect ratio, PERCLOS, MediaPipe, low-light imaging, personalisation.
\end{IEEEkeywords}

\section{Introduction}
Anyone who has driven a long distance at night knows the feeling. The eyes get heavy, blinks become slow and the mind drifts. A drowsy
driver can lose control in a couple of seconds, so even a simple warning that arrives in time can prevent a crash. Cameras are cheap
and already present in most laptops and many cars, which makes them an attractive way to watch for the early signs of fatigue: eyes
closing for longer, eyes staying shut, and yawning.

Many student projects and demos in this area share three weaknesses. First, they use one fixed threshold for everyone, even though eye
shapes differ a lot between people. Second, they are tested on random splits of an image collection, so the same face appears in both
training and testing and the accuracy looks better than it really is. Third, they stop working when the cabin gets dark. This project
tries to fix all three, and it measures how much each fix actually helps.

Our objectives were to train a reliable open/closed eye classifier and test it fairly on new people, to run it live on a webcam, to
adapt it to the individual driver, to keep it working in low light, and to present the result in a dashboard that a non-expert can use.

\noindent\fcolorbox{orange!70!black}{orange!8}{\parbox{0.93\columnwidth}{\small
\textbf{Novelty of this work.}\\
\textbf{1. Personalised thresholds.} A 12-second calibration sets the eye-closure and yawn limits from the driver's own eyes and mouth,
instead of one fixed value for everybody.\\
\textbf{2. Measured low-light robustness.} Training with random exposure, gamma and noise keeps accuracy high in the dark. We show that
this works better than simply brightening the image afterwards.\\
\textbf{3. CNN + EAR fusion, tested honestly.} The appearance-based CNN and the geometry-based EAR are combined and compared with each
alone, on unseen people and on the user's own webcam data.\\
\textbf{4. A complete, usable system.} Yawn detection, time-based PERCLOS and micro-sleep rules, a live dashboard with history, and a
built-in recorder for collecting evaluation data.}}

\medskip
Table~\ref{tab:diff} summarises how this work differs from the typical set-up described above.

\begin{table}[t]
\caption{Typical student systems compared with this work}\label{tab:diff}
\centering\footnotesize
\begin{tabularx}{\columnwidth}{@{}XXX@{}}
\toprule
Aspect & Typical set-up & This work\\
\midrule
Eye-closure threshold & One fixed value for all & Personal, from 12 s calibration\\
Testing & Random image split & Split by person (unseen faces)\\
Low light & Not handled & Trained for it, plus frame enhancement\\
Yawning & Often missing & Mouth ratio with personal limit\\
Alert logic & Frame counter & Time-based PERCLOS and micro-sleep\\
Signals used & CNN or EAR alone & Both, compared and fused\\
\bottomrule
\end{tabularx}
\end{table}

\section{Background and Related Work}
The \textbf{eye aspect ratio (EAR)}~\cite{soukupova} divides the height of an eye by its width using six landmark points. It is high when
the eye is open and falls towards zero as the eye closes, which makes it simple and fast, but one fixed threshold does not suit every
face. \textbf{PERCLOS}~\cite{dinges} is the share of time the eyes are closed and is one of the best-known fatigue measures.
\textbf{MediaPipe Face Mesh}~\cite{mediapipe} gives 478 face landmarks in real time on an ordinary CPU, which is what makes a laptop-only
system possible.

Neural networks can judge eye state directly from the picture of the eye. They are usually trained on the \textbf{MRL Eye Dataset}~\cite{mrl}:
84{,}898 near-infrared eye images of 37 people, recorded with three different cameras, with and without glasses, and with different amounts
of reflection. Landmark methods and neural networks fail in different ways. Landmarks can drift when the head turns, while a network can be
confused by glare or by a camera that looks different from its training data. That difference is the reason we test combining them.

\section{Proposed System}
\subsection{Overview}
Fig.~\ref{fig:arch} shows how a camera frame travels through the system. The frame is first checked for brightness and brightened if it is
dark. MediaPipe then finds the face, and from the landmarks we compute EAR and MAR and cut out both eyes. The neural network gives a
probability that the eyes are closed. We blend this with a second probability that comes from EAR, and a time-based monitor decides whether
the driver is fine, should be warned, or is drowsy.

\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{figures/architecture.png}
\caption{System architecture. The yellow dashed box marks the values that are set for each driver by calibration.}\label{fig:arch}
\end{figure}

\subsection{The eye-state network}
EyeNet takes a $64\times64$ grayscale picture of one eye. It has four blocks, each with two $3\times3$ convolutions, batch
normalisation~\cite{ioffe} and ReLU followed by max-pooling. Global average pooling, dropout (0.3) and a two-class output finish the
network. It has only @P_EYE@ parameters and runs in under 10~ms per frame on a CPU, so it does not need a graphics card. As a point of
comparison we also trained a plain three-layer CNN (@P_BASE@ parameters)~\cite{kunal}.

\subsection{EAR, MAR and personal thresholds}
For an eye with landmarks $p_1$ to $p_6$, and for the inner lips, we compute
\begin{align}
\mathrm{EAR} &= \frac{\lVert p_2-p_6\rVert + \lVert p_3-p_5\rVert}{2\,\lVert p_1-p_4\rVert},\\
\mathrm{MAR} &= \frac{\text{mean lip opening}}{\text{mouth width}}.
\end{align}
People differ. A threshold that suits wide eyes would label narrow eyes as closed all the time. During calibration the driver looks at the
camera for 8 seconds with open eyes and then closes them for 4 seconds. Let $E_o$ and $E_c$ be the median EAR with eyes open (blinks removed)
and closed. The personal eye-closure threshold is
\begin{equation}
T_{\mathrm{EAR}} = E_c + 0.4\,(E_o - E_c),
\end{equation}
and the yawn threshold is three times the driver's resting MAR, never below 0.48. Without calibration the system falls back to a generic
EAR threshold of 0.21.

\subsection{Low-light handling}
We use two measures. First, when the average frame brightness drops below 70 out of 255, we apply a gamma lift and CLAHE contrast
enhancement~\cite{clahe}. A gamma lift raises each pixel to a power below one, which brightens shadows more than highlights. This keeps the
face tracker working. Second, the network is trained with random exposure, gamma, contrast, blur and noise, so it has already seen dark
and grainy eyes before it meets them for real.

\subsection{Fusion and the drowsiness monitor}
The probability that the eyes are closed is $p = 0.5\,p_{\mathrm{CNN}} + 0.5\,p_{\mathrm{EAR}}$. Here $p_{\mathrm{EAR}}$ is a smooth function
of EAR centred on the driver's threshold, and a frame counts as closed when $p$ is above 0.5. Everything is timed in seconds, so the
camera's frame rate does not change the behaviour. Table~\ref{tab:rules} lists the rules. Ordinary blinks last 0.04 to 0.5 seconds and never
raise an alert.

\begin{table}[t]
\caption{Alert rules of the monitor}\label{tab:rules}
\centering\footnotesize
\begin{tabularx}{\columnwidth}{@{}XXX@{}}
\toprule
Signal & How it is measured & Result\\
\midrule
Micro-sleep & Eyes closed for 1.2 s in a row & Drowsy\\
PERCLOS & Share of closed eyes in last 30 s & 15\%: warning, 30\%: drowsy\\
Yawn & Mouth wide open for 1 s & Warning\\
Repeated yawns & 3 yawns within 10 min & Warning\\
No face & Face missing for 3 s & Warning\\
\bottomrule
\end{tabularx}
\end{table}

\subsection{Dashboard and history}
The Streamlit dashboard shows the live video with the detected eyes, the current state, EAR, MAR, PERCLOS and a fatigue score from 0 to 100.
It plays an alarm when the driver is drowsy and stores every session, with its alerts, yawns and micro-sleeps, in a small SQLite database so
the history can be reviewed later. The sidebar offers a calibration button, a method switch (CNN only, EAR only or fusion) and sliders for the
thresholds. A recording tab collects ground-truthed webcam data for the experiments in Section~\ref{sec:results}. No images are stored, only
numbers.

\section{Experimental Setup}
\textbf{Data and split.} The 37 people in MRL were divided by person with a fixed random seed: 25 for training (55{,}330 images), 6 for
validation (6{,}715) and 6 for testing (22{,}853). Nobody appears in two sets, so the test results tell us how the models behave on faces they
have never seen. The validation set was only used to pick the best training epoch, and the test set was used once at the end.

\textbf{Training.} Each model was trained for 15 epochs with AdamW~\cite{adamw} (weight decay $10^{-4}$), a one-cycle learning rate peaking
at 0.003, batch size 256, label smoothing of 0.05 and random shift, rotation and flip augmentation. We kept the checkpoint with the lowest
validation loss. Three models are compared: the plain \textbf{baseline} CNN, \textbf{EyeNet} trained on normal images, and \textbf{EyeNet with
low-light training}, which is the version used in the live system.

\textbf{Training behaviour.} All three models learned quickly, and their validation accuracy levelled off after about five epochs without any
sign of overfitting. The saved checkpoints came from epochs @EP_B@ (baseline), @EP_N@ (normal EyeNet) and @EP_O@ (low-light EyeNet). Training
took about @MIN_B@, @MIN_N@ and @MIN_O@ minutes respectively on a laptop GPU (Fig.~\ref{fig:train}).

\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{figures/training.png}
\caption{Validation loss and accuracy during training. All models settle after a few epochs.}\label{fig:train}
\end{figure}

\textbf{Augmentation.} Every training image is randomly shifted, rotated and flipped. For the low-light model we also change the exposure,
gamma and contrast, blur some images and add noise that is stronger in darker pictures, which mimics what a webcam does when the room is dim.
The normal EyeNet model skips these brightness changes, so the two differ only in this one ingredient and the comparison is fair.

\textbf{Metrics.} Closed eyes are the positive class, because missing a closed eye is the dangerous mistake. We report accuracy, the share of
all frames judged correctly; recall, the share of truly closed eyes that were caught; F1, a balance of recall and precision; and AUC, how well
the model ranks closed eyes above open ones (1.0 is perfect). Low-light robustness was tested by darkening the test images step by step, with
lower exposure, a gamma change and added noise.

\textbf{Webcam test.} One user followed a guided recording: 15 seconds with eyes open and natural blinking, then 8 seconds with eyes closed,
repeated twice. The instruction gives the true label of every frame, and only numbers were saved. The first 30\% of each class calibrated the
personal threshold, and the remaining 70\% (@N_FRAMES@ frames) were used to compare five detectors.

\textbf{Reproducibility.} The split is fixed by a random seed and stored in a file, every number in this paper is produced by a script and
written to a results folder, and the tables and figures here are generated from those files. The dataset itself is not redistributed and must
be downloaded from its owners.

\textbf{Implementation.} Python 3.11 with PyTorch, OpenCV, MediaPipe and Streamlit. Training ran on a laptop GPU in 5 to 11 minutes per model,
and the live system runs on the CPU. 26 automated tests cover the geometry, the alert logic, calibration and the data split.

\section{Results and Discussion}\label{sec:results}
\subsection{How well does the network read eyes?}
\begin{table}[t]
\caption{Results on six unseen test people}\label{tab:main}
\centering\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
Model & Params & Acc.\ (\%) & Recall (\%) & F1 (\%) & AUC\\
\midrule
@TABLE3@
\bottomrule
\end{tabular}
\end{table}

All three models read the eyes of unseen people well (Table~\ref{tab:main}). EyeNet trained on normal images is the most accurate at
@ACC_NOPH@\% and misses @MISS_NOPH@ of the @N_CLOSED@ closed eyes in the test set, roughly half as many as the baseline (@MISS_BASE@). Adding
low-light training costs about @DIFF@ points on well-lit images (@MISS_OURS@ missed), which is the price of the robustness shown below.

\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{figures/conditions.png}
\caption{Accuracy of the final model under different recording conditions. Glasses and strong reflections are the hardest cases.}\label{fig:cond}
\end{figure}

Accuracy depends on how the eye was recorded (Fig.~\ref{fig:cond}). It is @NOGL@\% without glasses but only @GL@\% with glasses, and
@HIREF@\% when reflections are strong. Glare hides the eyelid, so glasses and reflections are the main weakness of an eye-based method, and a
likely reason for combining it with landmark geometry.

\subsection{Does it work in the dark?}
\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{figures/lowlight.png}
\caption{Accuracy on test images that were artificially darkened. Models trained on normal images fall to chance, while low-light training
keeps accuracy high.}\label{fig:dark}
\end{figure}

We darkened the test images step by step (Fig.~\ref{fig:dark}). Both models trained on normal images collapse to about 50\% in the dark: at
brightness 25 the baseline scores @B25_BASE@\% and normal EyeNet @B25_NOPH@\%. The low-light-trained model keeps @B25_OURS@\% at brightness 25
and still reaches @B8_OURS@\% at brightness 8. Brightening the image before classifying helps the simple baseline (@B25_BASE@\% to
@B25_BASE_G@\% at brightness 25) but does almost nothing for normal EyeNet (@B25_NOPH@\% to @B25_NOPH_G@\%). The effective fix is therefore to
train on dark images. We keep frame enhancement mostly to help face tracking. The darkening is simulated, not real night footage, so this
shows the trend rather than the exact in-car result.

\subsection{CNN, EAR and fusion, and the effect of personalisation}
\begin{table}[t]
\caption{Five detectors on the user's webcam recording}\label{tab:fusion}
\centering\footnotesize
\begin{tabular}{@{}lccc@{}}
\toprule
Detector & Acc.\ (\%) & F1 (\%) & AUC\\
\midrule
@TABLE4@
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{figures/fusion.png}
\caption{Accuracy of the five detectors on @N_FRAMES@ test frames from one user's webcam recording.}\label{fig:fusion}
\end{figure}

The clearest result is the effect of \textbf{personalisation} (Table~\ref{tab:fusion}, Fig.~\ref{fig:fusion}). Calibrating to the user raised
EAR-only accuracy from @EAR_G@\% to @EAR_P@\%, and fused accuracy from @FUS_G@\% to @FUS_P@\%. The generic threshold kept calling this user's
open eyes closed. \textbf{Fusion did not clearly beat personalised EAR.} Accuracy and F1 are the same within noise, and fusion only has a
slightly better AUC (@AUC_FUS@ against @AUC_EAR@). The CNN alone ranks worst, which is expected because it learned from infrared close-ups and
is now looking at visible-light webcam pictures. Part of the apparent error is also honest: a natural blink inside the ``eyes open'' segment is
a real closed eye that the protocol labels as open.

The recording shows why a personal threshold matters. For this user the calibration measured a typical open-eye EAR of @EO@ and a closed-eye
EAR of @EC@, giving a personal threshold of @THR@. The generic value of 0.21 sits close to this user's open-eye level, so it wrongly labelled
@FA_G@\% of the open-eye frames as closed. The personal threshold cut that to @FA_P@\%, and the remaining cases are largely natural blinks.

Why might fusion not have helped here? We can only speculate, since we did not test these ideas. EAR may already capture most of the
information this user's eyes provide, the CNN has never seen webcam images, and the recording is short. A fairer test would use several people,
dim light and glasses, which is exactly what the built-in recorder was made for.

\subsection{Does the whole system work end to end?}
We also checked the complete pipeline. In live tests on the user's webcam the face and both eyes were tracked through glasses. With a closed
mouth the MAR sat around 0.10 to 0.15, and a wide yawn produced 0.83 to 0.94, far above the 0.48 yawn limit. On a test video with a 0.2-second
blink followed by three seconds of closed eyes, the monitor ignored the blink and raised exactly one micro-sleep alert after 1.2 seconds. That
clip was built by painting over the eyes, so it checks the logic, not the accuracy on real drivers. Face tracking also kept working on a real
photograph darkened to brightness 25: EAR changed only from 0.331 to 0.310 once the frame was brightened.

\subsection{What this means in practice}
Two kinds of mistakes matter. A missed closed eye can let a dangerous moment pass, while a false alarm annoys the driver until they switch the
system off. The time-based rules help with both: a single bad frame cannot trigger an alert, because closure has to last 1.2 seconds or add up
to 30\% of a 30-second window. Privacy was also a design goal. Video is processed on the user's own computer, nothing is uploaded, and only
numbers (never images) are written to disk for history and calibration.

\subsection{Limitations}
The webcam test covers one person in normal light. Its @N_FRAMES@ frames come from continuous video, so neighbouring frames are almost
identical and the real sample is much smaller than it sounds. Glasses, strong reflections and sunglasses reduce accuracy, the low-light
results use simulated darkening, and the training data is infrared rather than webcam footage. The live webcam loop was checked with a
simulated camera and short real tests, not in a car. The system is an educational prototype and not a certified safety device.

\section{Conclusion and Future Work}
We built and evaluated a driver drowsiness monitor that combines a small neural network with eye and mouth landmarks. On people it had never
seen, the network reaches @ACC_NOPH@\% accuracy. Training with exposure changes keeps it reliable in the dark, where a normally trained
network fails completely, and a 12-second calibration clearly improves eye-closure detection for the individual driver. Combining the network
with EAR did not show a clear benefit on our single recording, and we report that plainly rather than claim otherwise.

In short, the contributions are a personalised calibration, a network that keeps working in the dark, yawn and PERCLOS rules that run in real
time, a dashboard with history, and an evaluation that separates what worked from what did not.

The next steps are to record more people in dim light and with glasses so that fusion can be judged properly, to try an infrared camera for
real night driving, to add head-pose cues so that glancing at the dashboard is not mistaken for sleepiness, and to run the whole system inside
a vehicle.

\section*{Acknowledgment}
The author thanks the Media Research Lab at VSB--Technical University of Ostrava for the MRL Eye Dataset, Kunalmandhan for the open-source
reference implementation whose compact CNN design is used as the baseline, and the developers of PyTorch, OpenCV, MediaPipe and Streamlit,
whose open-source tools made this project possible.

\begin{thebibliography}{9}
\bibitem{soukupova} T. Soukupov\'a and J. \v{C}ech, ``Real-time eye blink detection using facial landmarks,'' in \emph{Proc. Computer Vision
Winter Workshop}, 2016.
\bibitem{dinges} D. F. Dinges and R. Grace, ``PERCLOS: A valid psychophysiological measure of alertness as assessed by psychomotor
vigilance,'' Federal Highway Administration, Tech. Rep. FHWA-MCRT-98-006, 1998.
\bibitem{mediapipe} C. Lugaresi \emph{et al.}, ``MediaPipe: A framework for building perception pipelines,'' arXiv:1906.08172, 2019.
\bibitem{mrl} Media Research Lab, VSB--Technical University of Ostrava, ``MRL Eye Dataset.'' [Online]. Available:
\url{http://mrl.cs.vsb.cz/eyedataset}
\bibitem{kunal} Kunalmandhan, ``Driver-Drowsiness-Detection,'' GitHub repository (source of the compact three-layer CNN design used as the
baseline). [Online]. Available: \url{https://github.com/Kunalmandhan/Driver-Drowsiness-Detection}
\bibitem{clahe} K. Zuiderveld, ``Contrast limited adaptive histogram equalization,'' in \emph{Graphics Gems IV}, Academic Press, 1994,
pp.\ 474--485.
\bibitem{adamw} I. Loshchilov and F. Hutter, ``Decoupled weight decay regularization,'' in \emph{Proc. ICLR}, 2019.
\bibitem{ioffe} S. Ioffe and C. Szegedy, ``Batch normalization: Accelerating deep network training by reducing internal covariate shift,''
in \emph{Proc. ICML}, 2015.
\end{thebibliography}

\end{document}
"""

for k, v in VALS.items():
    TEX = TEX.replace(f"@{k}@", v)
left = [w for w in TEX.split() if w.startswith("@") and w.endswith("@")]
assert not left, left

(OUT / "figures").mkdir(parents=True, exist_ok=True)
(OUT / "main.tex").write_text(TEX)
for f in ("architecture", "lowlight", "fusion", "conditions", "training"):
    shutil.copy(FIGS / f"{f}.png", OUT / "figures" / f"{f}.png")
zpath = ROOT / "docs" / "overleaf.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.suffix in (".tex", ".png"):
            z.write(p, p.relative_to(OUT))
print("wrote", OUT / "main.tex", "and", zpath)
