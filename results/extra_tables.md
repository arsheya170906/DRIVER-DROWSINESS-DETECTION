## Multi-seed results (mean +- std over seeds; same person-level split)

| Model | seeds | Accuracy (%) | F1 closed (%) | Recall closed (%) | AUC |
|---|---|---|---|---|---|
| Baseline (Kunalmandhan's CNN) | 3 | 96.22 +- 0.50 | 96.08 +- 0.53 | 96.31 +- 0.90 | 0.9937 +- 0.0016 |
| EyeNet, normal training | 3 | 97.89 +- 0.15 | 97.83 +- 0.15 | 98.83 +- 0.12 | 0.9981 +- 0.0002 |
| EyeNet + low-light training | 3 | 96.65 +- 0.43 | 96.56 +- 0.43 | 97.71 +- 0.23 | 0.9949 +- 0.0012 |

## Seed-42 accuracy with subject-level 95% bootstrap CI

| Model | Accuracy (%) | 95% CI |
|---|---|---|
| Baseline (Kunalmandhan's CNN) | 96.74 | 94.19 - 98.22 |
| EyeNet, normal training | 98.06 | 96.67 - 98.81 |
| EyeNet + low-light training | 96.72 | 94.55 - 98.10 |

## Paired differences (accuracy points, subject bootstrap)

| Comparison | mean diff | 95% CI | P(first better) |
|---|---|---|---|
| eyenet_nophoto - baseline | +1.40 | +0.57 to +2.79 | 1.00 |
| eyenet - baseline | +0.02 | -0.18 to +0.38 | 0.45 |
| eyenet_nophoto - eyenet | +1.40 | +0.67 to +2.50 | 1.00 |

## Per-subject accuracy, seed 42 (%)

| Model | s0005 | s0014 | s0018 | s0026 | s0030 | s0036 |
|---|---|---|---|---|---|---|
| Baseline (Kunalmandhan's CNN) | 97.7 | 98.6 | 94.1 | 97.7 | 91.3 | 96.8 |
| EyeNet, normal training | 98.1 | 99.1 | 97.4 | 98.6 | 94.1 | 97.8 |
| EyeNet + low-light training | 97.6 | 98.5 | 94.3 | 97.8 | 92.3 | 96.6 |

## In-family darkening (same family as the training augmentation): accuracy (%), mean over seeds

| Level | brightness | Baseline (Kunalmandhan's CNN) | EyeNet, normal training | EyeNet + low-light training |
|---|---|---|---|---|
| 0.2 | 61 | 95.5 +- 0.3 | 96.0 +- 0.2 | 96.7 +- 0.4 |
| 0.4 | 41 | 76.6 +- 6.0 | 69.2 +- 4.3 | 96.7 +- 0.4 |
| 0.6 | 25 | 55.2 +- 2.0 | 55.6 +- 0.9 | 96.1 +- 0.4 |
| 0.8 | 13 | 52.0 +- 0.2 | 48.1 +- 0.0 | 93.9 +- 0.8 |

## Out-of-family: photon-limited shot noise: accuracy (%), mean over seeds

| Level | brightness | Baseline (Kunalmandhan's CNN) | EyeNet, normal training | EyeNet + low-light training |
|---|---|---|---|---|
| 0.2 | 79 | 88.9 +- 3.2 | 53.9 +- 1.9 | 95.6 +- 0.7 |
| 0.4 | 71 | 86.7 +- 5.4 | 52.1 +- 1.9 | 95.3 +- 0.7 |
| 0.6 | 62 | 81.1 +- 9.6 | 50.0 +- 1.2 | 94.9 +- 0.8 |
| 0.8 | 49 | 68.9 +- 11.0 | 48.3 +- 0.2 | 94.0 +- 1.1 |

## Out-of-family: uneven side illumination: accuracy (%), mean over seeds

| Level | brightness | Baseline (Kunalmandhan's CNN) | EyeNet, normal training | EyeNet + low-light training |
|---|---|---|---|---|
| 0.2 | 72 | 96.5 +- 0.7 | 89.9 +- 1.3 | 96.3 +- 0.5 |
| 0.4 | 57 | 94.5 +- 1.0 | 81.5 +- 2.6 | 95.3 +- 0.9 |
| 0.6 | 45 | 82.6 +- 3.9 | 69.9 +- 2.4 | 92.9 +- 1.3 |
| 0.8 | 33 | 58.9 +- 1.8 | 59.2 +- 0.6 | 87.6 +- 2.4 |
