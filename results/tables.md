## Held-out test subjects

| Model | Params | CPU ms/frame | Accuracy | Precision (closed) | Recall (closed) | F1 (closed) | AUC |
|---|---|---|---|---|---|---|---|
| Baseline CNN (reference arch.) | 170,946 | 1.78 | 0.9674 | 0.9596 | 0.9733 | 0.9664 | 0.9950 |
| EyeNet (no photometric aug.) | 210,834 | 5.65 | 0.9806 | 0.9731 | 0.9870 | 0.9800 | 0.9979 |
| EyeNet + photometric aug. (ours) | 210,834 | 8.80 | 0.9672 | 0.9547 | 0.9784 | 0.9664 | 0.9949 |

## Low-light robustness (test accuracy on synthetically darkened images)

| Brightness level | Baseline CNN (reference arch.) raw / gamma / gamma+CLAHE | EyeNet (no photometric aug.) raw / gamma / gamma+CLAHE | EyeNet + photometric aug. (ours) raw / gamma / gamma+CLAHE |
|---|---|---|---|
| 88 | 0.967 / 0.947 / 0.913 | 0.981 / 0.980 / 0.975 | 0.967 / 0.965 / 0.952 |
| 61 | 0.952 / 0.938 / 0.928 | 0.957 / 0.958 / 0.909 | 0.968 / 0.964 / 0.960 |
| 41 | 0.713 / 0.921 / 0.887 | 0.704 / 0.719 / 0.635 | 0.966 / 0.961 / 0.962 |
| 25 | 0.534 / 0.871 / 0.811 | 0.549 / 0.550 / 0.530 | 0.963 / 0.946 / 0.953 |
| 13 | 0.519 / 0.701 / 0.635 | 0.481 / 0.482 / 0.482 | 0.937 / 0.918 / 0.929 |
| 8 | 0.519 / 0.545 / 0.533 | 0.481 / 0.481 / 0.481 | 0.886 / 0.883 / 0.888 |

## EyeNet accuracy by condition

| Group | Condition | n | Accuracy | F1 (closed) |
|---|---|---|---|---|
| glasses | no glasses | 16,568 | 0.9845 | 0.9816 |
| glasses | glasses | 6,285 | 0.9216 | 0.9411 |
| reflections | no reflections | 18,278 | 0.9785 | 0.9799 |
| reflections | low reflections | 1,540 | 0.9779 | 0.9179 |
| reflections | high reflections | 3,035 | 0.8939 | 0.8614 |
| lighting | bad lighting | 14,560 | 0.9589 | 0.9604 |
| lighting | good lighting | 8,293 | 0.9819 | 0.9791 |
| sensor | RealSense SR300 | 20,118 | 0.9631 | 0.9656 |
| sensor | IDS Imaging | 1,614 | 0.9975 | 0.9512 |
| sensor | Aptina | 1,121 | 0.9982 | 0.9967 |
| gender | male | 16,660 | 0.9678 | 0.9703 |
| gender | female | 6,193 | 0.9658 | 0.9493 |
