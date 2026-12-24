# Retrain evaluation: final-epoch weights (exploratory, not the registered checkpoint rule)

**Generated**: 2026-12-25 03:27 +05:00
**Script**: `retrain_evaluate.py` (auto-generated report, do not hand-edit).
**Rules**: `preregistration_retrain.md`; chance 1.5708 rad, floor 0.1 rad, α = 0.00833.

## Noisy runs

### Verdict per cell

- H × cnn_attention (3 seeds): **UNINTERPRETABLE (control or norm gate failed)**
- M × cnn_attention (3 seeds): **NULL, but the H1-phase control failed on this trunk: not informative about the combination**
- R × cnn_attention (3 seeds): **NULL, but the H1-phase control failed on this trunk: not informative about the combination**
- P × cnn_attention (3 seeds): **NULL, but the H1-phase control failed on this trunk: not informative about the combination**
- H × tcn (3 seeds): **NOT REPRODUCIBLE (significant in some seeds only)**
- M × tcn (3 seeds): **NULL, but the H1-phase control failed on this trunk: not informative about the combination**
- R × tcn (3 seeds): **NULL, but the H1-phase control failed on this trunk: not informative about the combination**
- P × tcn (3 seeds): **NULL, but the H1-phase control failed on this trunk: not informative about the combination**

### Runs

| Arm | Trunk | Seed | MAE | margin | z | p | SNR terciles | face-on | edge-on | circ_r | mchirp R² | norms | train / val loss at end | best epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | cnn_attention | 101 | 1.4019 | +0.1689 | +13.32 | 0.0001 | 1.482 / 1.414 / 1.310 | 1.373 | 1.403 | 0.07 | 0.908 | 0.66, 0.68 | 0.297 / 0.874 | 21 |
| H | cnn_attention | 202 | 1.5317 | +0.0391 | +3.01 | 0.0016 | 1.557 / 1.524 / 1.514 | 1.560 | 1.503 | 0.03 | 0.899 | 0.73, 0.66 | 0.224 / 0.972 | 15 |
| H | cnn_attention | 303 | 1.3402 | +0.2306 | +18.01 | 0.0001 | 1.456 / 1.343 / 1.221 | 1.320 | 1.345 | 0.01 | 0.916 | 0.83, 0.85 | 0.172 / 0.812 | 19 |
| H | tcn | 101 | 1.5397 | +0.0311 | +3.01 | 0.0022 | 1.578 / 1.507 / 1.534 | 1.535 | 1.538 | 0.93 | 0.959 | 0.89, 0.88 | 0.994 / 0.983 | 57 |
| H | tcn | 202 | 1.5657 | +0.0051 | +1.62 | 0.0546 | 1.585 / 1.541 / 1.572 | 1.585 | 1.568 | 0.97 | 0.955 | 0.88, 0.92 | 0.998 / 0.991 | 47 |
| H | tcn | 303 | 1.5693 | +0.0015 | -0.80 | 0.7910 | 1.589 / 1.539 / 1.579 | 1.594 | 1.571 | 1.00 | 0.961 | 0.93, 0.94 | 0.997 / 1.007 | 59 |
| M | cnn_attention | 101 | 1.5822 | -0.0114 | -0.90 | 0.8174 | 1.576 / 1.581 / 1.589 | 1.605 | 1.580 | 0.06 | 0.905 | 0.59, 0.62 | 0.536 / 1.004 | 15 |
| M | cnn_attention | 202 | 1.5555 | +0.0153 | +1.22 | 0.1112 | 1.569 / 1.555 / 1.543 | 1.568 | 1.577 | 0.02 | 0.902 | 0.56, 0.61 | 0.563 / 0.993 | 15 |
| M | cnn_attention | 303 | 1.5671 | +0.0037 | +0.26 | 0.3976 | 1.561 / 1.539 / 1.602 | 1.569 | 1.572 | 0.06 | 0.919 | 0.61, 0.64 | 0.619 / 1.001 | 16 |
| M | tcn | 101 | 1.5734 | -0.0026 | -1.36 | 0.9138 | 1.571 / 1.551 / 1.597 | 1.576 | 1.568 | 0.91 | 0.964 | 0.95, 0.86 | 0.994 / 1.001 | 66 |
| M | tcn | 202 | 1.5803 | -0.0095 | -1.79 | 0.9640 | 1.600 / 1.565 / 1.576 | 1.581 | 1.564 | 0.70 | 0.958 | 0.65, 0.88 | 0.984 / 1.004 | 52 |
| M | tcn | 303 | 1.5833 | -0.0125 | -1.78 | 0.9636 | 1.575 / 1.566 / 1.609 | 1.594 | 1.568 | 0.79 | 0.963 | 0.92, 0.75 | 0.989 / 1.005 | 70 |
| P | cnn_attention | 101 | 1.5946 | -0.0238 | -1.89 | 0.9715 | 1.629 / 1.579 / 1.576 | 1.579 | 1.552 | 0.01 | 0.913 | 0.51, 0.55 | 0.511 / 1.007 | 15 |
| P | cnn_attention | 202 | 1.5844 | -0.0136 | -1.16 | 0.8805 | 1.576 / 1.597 / 1.580 | 1.603 | 1.583 | 0.06 | 0.909 | 0.70, 0.40 | 0.360 / 1.006 | 15 |
| P | cnn_attention | 303 | 1.5765 | -0.0057 | -0.49 | 0.6817 | 1.546 / 1.612 / 1.572 | 1.619 | 1.573 | 0.03 | 0.914 | 0.65, 0.53 | 0.377 / 1.002 | 15 |
| P | tcn | 101 | 1.5602 | +0.0106 | -0.46 | 0.6786 | 1.570 / 1.556 / 1.555 | 1.527 | 1.573 | 0.82 | 0.960 | 0.88, 0.97 | 0.990 / 0.997 | 67 |
| P | tcn | 202 | 1.5604 | +0.0104 | -0.49 | 0.6848 | 1.571 / 1.555 / 1.555 | 1.527 | 1.573 | 0.83 | 0.956 | 0.94, 0.94 | 0.990 / 0.997 | 50 |
| P | tcn | 303 | 1.5581 | +0.0127 | -0.43 | 0.6669 | 1.570 / 1.551 / 1.553 | 1.520 | 1.575 | 0.89 | 0.964 | 0.95, 0.54 | 0.990 / 0.996 | 72 |
| R | cnn_attention | 101 | 1.5769 | -0.0061 | -0.55 | 0.7030 | 1.591 / 1.573 / 1.566 | 1.603 | 1.531 | 0.04 | 0.909 | 0.69, 0.58 | 0.597 / 1.001 | 17 |
| R | cnn_attention | 202 | 1.5715 | -0.0007 | -0.11 | 0.5415 | 1.583 / 1.543 / 1.589 | 1.621 | 1.519 | 0.04 | 0.907 | 0.64, 0.49 | 0.592 / 0.999 | 17 |
| R | cnn_attention | 303 | 1.5700 | +0.0008 | -0.04 | 0.5136 | 1.583 / 1.571 / 1.556 | 1.573 | 1.553 | 0.07 | 0.908 | 0.56, 0.59 | 0.549 / 0.999 | 17 |
| R | tcn | 101 | 1.5671 | +0.0037 | -1.08 | 0.8606 | 1.573 / 1.562 / 1.567 | 1.538 | 1.579 | 0.76 | 0.956 | 0.88, 0.88 | 0.989 / 1.000 | 52 |
| R | tcn | 202 | 1.5675 | +0.0033 | -0.47 | 0.6811 | 1.573 / 1.557 / 1.573 | 1.529 | 1.577 | 0.62 | 0.958 | 0.77, 0.69 | 0.980 / 0.998 | 57 |
| R | tcn | 303 | 1.5603 | +0.0105 | -0.37 | 0.6411 | 1.568 / 1.558 / 1.554 | 1.530 | 1.573 | 0.80 | 0.950 | 0.82, 0.90 | 0.988 / 0.997 | 65 |

## Noise-free runs

### Verdict per cell

- H × cnn_attention (1 seeds): **RECOVERED**
- M × cnn_attention (1 seeds): **NULL**
- R × cnn_attention (1 seeds): **NULL**
- H × tcn (1 seeds): **DETECTED, below the recovery criterion**
- M × tcn (1 seeds): **DETECTED, below the recovery criterion**
- R × tcn (1 seeds): **NULL, but the H1-phase control failed on this trunk: not informative about the combination**

### Runs

| Arm | Trunk | Seed | MAE | margin | z | p | SNR terciles | face-on | edge-on | circ_r | mchirp R² | norms | train / val loss at end | best epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | cnn_attention | 101 | 0.1570 | +1.4138 | +110.45 | 0.0001 | 0.163 / 0.156 / 0.152 | 0.149 | 0.176 | 0.03 | 0.996 | 1.08, 1.15 | 0.017 / 0.025 | 80 |
| H | tcn | 101 | 0.0884 | +1.4823 | +115.48 | 0.0001 | 0.086 / 0.089 / 0.090 | 0.078 | 0.103 | 0.03 | 0.990 | 1.14, 1.54 | 0.014 / 0.009 | 79 |
| M | cnn_attention | 101 | 1.5687 | +0.0021 | +0.09 | 0.4652 | 1.567 / 1.591 / 1.549 | 1.585 | 1.567 | 0.12 | 0.998 | 0.63, 0.69 | 0.892 / 0.998 | 66 |
| M | tcn | 101 | 1.0656 | +0.5052 | +39.37 | 0.0001 | 1.079 / 1.032 / 1.086 | 1.047 | 1.110 | 0.13 | 0.999 | 0.66, 0.57 | 0.781 / 0.781 | 74 |
| R | cnn_attention | 101 | 1.5842 | -0.0134 | -1.28 | 0.9035 | 1.562 / 1.603 / 1.587 | 1.595 | 1.549 | 0.17 | 0.998 | 0.66, 0.64 | 0.897 / 1.000 | 68 |
| R | tcn | 101 | 1.5749 | -0.0041 | -0.84 | 0.8011 | 1.572 / 1.587 / 1.566 | 1.545 | 1.565 | 0.50 | 0.998 | 0.39, 0.85 | 0.979 / 1.001 | 56 |

