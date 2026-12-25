# Retrain evaluation — exploratory

**Runs**: `runs/phic_psi_retrain_fresh`
**Generated**: 2026-12-25 14:44 +05:00
**Script**: `retrain_evaluate.py` (auto-generated report, do not hand-edit).
**Rules**: `exploratory_fresh_noise.md`; chance 1.5708 rad, floor 0.1 rad, α = 0.00833.

## Noisy runs

### Verdict per cell

- H × cnn_attention (3 seeds): **RECOVERED**
- M × cnn_attention (3 seeds): **NOT REPRODUCIBLE (significant in some seeds only)**
- R × cnn_attention (3 seeds): **NULL**

### Runs

| Arm | Trunk | Seed | MAE | margin | z | p | SNR terciles | face-on | edge-on | circ_r | mchirp R² | norms | train / val loss at end | best epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H | cnn_attention | 101 | 0.9729 | +0.5979 | +46.66 | 0.0001 | 1.120 / 0.947 / 0.852 | 0.990 | 0.974 | 0.05 | 0.974 | 0.94, 0.96 | 0.533 / 0.534 | 197 |
| H | cnn_attention | 202 | 0.9843 | +0.5865 | +45.86 | 0.0001 | 1.121 / 0.967 / 0.864 | 1.007 | 0.983 | 0.07 | 0.973 | 1.01, 1.01 | 0.549 / 0.549 | 195 |
| H | cnn_attention | 303 | 0.9842 | +0.5866 | +45.47 | 0.0001 | 1.143 / 0.959 / 0.851 | 0.989 | 0.976 | 0.04 | 0.974 | 1.03, 0.99 | 0.531 / 0.542 | 200 |
| M | cnn_attention | 101 | 1.5777 | -0.0069 | -0.61 | 0.7297 | 1.576 / 1.588 / 1.568 | 1.596 | 1.557 | 0.14 | 0.975 | 0.76, 0.77 | 0.953 / 1.001 | 180 |
| M | cnn_attention | 202 | 1.5346 | +0.0362 | +2.96 | 0.0015 | 1.553 / 1.545 / 1.506 | 1.495 | 1.554 | 0.12 | 0.973 | 0.73, 0.75 | 0.939 / 0.980 | 196 |
| M | cnn_attention | 303 | 1.5729 | -0.0021 | -0.27 | 0.6066 | 1.575 / 1.596 / 1.548 | 1.577 | 1.588 | 0.15 | 0.974 | 0.73, 0.73 | 0.949 / 1.003 | 196 |
| R | cnn_attention | 101 | 1.5650 | +0.0058 | -0.10 | 0.5436 | 1.577 / 1.557 / 1.561 | 1.540 | 1.565 | 0.43 | 0.975 | 0.66, 0.69 | 0.955 / 1.000 | 131 |
| R | cnn_attention | 202 | 1.5804 | -0.0096 | -1.09 | 0.8607 | 1.567 / 1.584 / 1.591 | 1.563 | 1.569 | 0.22 | 0.975 | 0.62, 0.65 | 0.958 / 1.004 | 198 |
| R | cnn_attention | 303 | 1.5731 | -0.0023 | -0.58 | 0.7183 | 1.559 / 1.571 / 1.589 | 1.556 | 1.555 | 0.30 | 0.974 | 0.67, 0.62 | 0.957 / 1.001 | 155 |

## Noise-free runs

### Verdict per cell


### Runs

| Arm | Trunk | Seed | MAE | margin | z | p | SNR terciles | face-on | edge-on | circ_r | mchirp R² | norms | train / val loss at end | best epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

