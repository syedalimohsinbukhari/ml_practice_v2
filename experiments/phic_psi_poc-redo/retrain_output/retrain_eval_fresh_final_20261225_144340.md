# Retrain evaluation: final-epoch weights — exploratory

**Runs**: `runs/phic_psi_retrain_fresh`
**Generated**: 2026-12-25 14:43 +05:00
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
| H | cnn_attention | 101 | 0.9723 | +0.5985 | +46.83 | 0.0001 | 1.109 / 0.948 / 0.860 | 0.999 | 0.954 | 0.04 | 0.972 | 0.94, 0.96 | 0.533 / 0.534 | 197 |
| H | cnn_attention | 202 | 1.0002 | +0.5706 | +44.64 | 0.0001 | 1.153 / 0.977 / 0.871 | 1.011 | 0.997 | 0.07 | 0.972 | 1.01, 1.01 | 0.549 / 0.549 | 195 |
| H | cnn_attention | 303 | 0.9842 | +0.5866 | +45.47 | 0.0001 | 1.143 / 0.959 / 0.851 | 0.989 | 0.976 | 0.04 | 0.974 | 1.03, 0.99 | 0.531 / 0.542 | 200 |
| M | cnn_attention | 101 | 1.5752 | -0.0044 | -0.37 | 0.6412 | 1.581 / 1.582 / 1.563 | 1.595 | 1.562 | 0.13 | 0.976 | 0.76, 0.77 | 0.953 / 1.001 | 180 |
| M | cnn_attention | 202 | 1.5229 | +0.0479 | +3.74 | 0.0002 | 1.563 / 1.508 / 1.498 | 1.508 | 1.534 | 0.11 | 0.972 | 0.73, 0.75 | 0.939 / 0.980 | 196 |
| M | cnn_attention | 303 | 1.5865 | -0.0157 | -1.31 | 0.9025 | 1.586 / 1.620 / 1.554 | 1.587 | 1.610 | 0.12 | 0.973 | 0.73, 0.73 | 0.949 / 1.003 | 196 |
| R | cnn_attention | 101 | 1.5775 | -0.0067 | -1.01 | 0.8392 | 1.583 / 1.572 / 1.578 | 1.551 | 1.584 | 0.35 | 0.974 | 0.66, 0.69 | 0.955 / 1.000 | 131 |
| R | cnn_attention | 202 | 1.5815 | -0.0107 | -1.18 | 0.8774 | 1.578 / 1.583 / 1.584 | 1.561 | 1.575 | 0.24 | 0.973 | 0.62, 0.65 | 0.958 / 1.004 | 198 |
| R | cnn_attention | 303 | 1.5782 | -0.0074 | -1.00 | 0.8400 | 1.556 / 1.580 / 1.599 | 1.549 | 1.567 | 0.30 | 0.974 | 0.67, 0.62 | 0.957 / 1.001 | 155 |

## Noise-free runs

### Verdict per cell


### Runs

| Arm | Trunk | Seed | MAE | margin | z | p | SNR terciles | face-on | edge-on | circ_r | mchirp R² | norms | train / val loss at end | best epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

