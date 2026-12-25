# Retrain trajectories and share of the achievable margin

**Generated**: 2026-12-25 14:46 +05:00
**Script**: `retrain_trajectories.py` (auto-generated report, do not hand-edit).
**Source**: `retrain_eval_fresh_final_20261225_144340.csv` and each run's `history.csv`.

Losses are the mean 1 − cos(error) of the two periodic targets; 1 is chance.
Share = (1.571 − MAE) / (1.571 − ceiling) on the first 1,000 validation events, the ones the ceiling used.

| Arm | Trunk | Seed | Data | Training loss at epoch 1/40/80/120/160/last | Validation loss at the same epochs | Lowest validation | At the scored epoch | Last | Final LR | Share |
|---|---|---|---|---|---|---|---|---|---|---|
| H | cnn_attention | 101 | noisy | 1.00 / 0.98 / 0.70 / 0.61 / 0.55 / 0.53 | 1.01 / 0.99 / 0.70 / 0.61 / 0.56 / 0.53 | 0.534 @ 198 | 0.534 @ 200 | 0.534 | 2.5e-04 | +59.1% |
| H | cnn_attention | 202 | noisy | 1.00 / 0.98 / 0.72 / 0.62 / 0.58 / 0.55 | 0.99 / 1.00 / 0.74 / 0.63 / 0.59 / 0.55 | 0.536 @ 187 | 0.549 @ 200 | 0.549 | 5.0e-04 | +57.4% |
| H | cnn_attention | 303 | noisy | 1.00 / 0.98 / 0.70 / 0.61 / 0.59 / 0.53 | 1.00 / 0.98 / 0.70 / 0.62 / 0.58 / 0.54 | 0.533 @ 198 | 0.542 @ 200 | 0.542 | 5.0e-04 | +58.8% |
| M | cnn_attention | 101 | noisy | 1.00 / 0.98 / 0.98 / 0.97 / 0.96 / 0.95 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 / 1.00 | 0.993 @ 6 | 1.001 @ 200 | 1.001 | 6.3e-05 | +0.6% |
| M | cnn_attention | 202 | noisy | 1.00 / 0.98 / 0.98 / 0.97 / 0.96 / 0.94 | 1.00 / 1.01 / 1.00 / 1.01 / 1.00 / 0.98 | 0.980 @ 200 | 0.980 @ 200 | 0.980 | 2.5e-04 | +5.5% |
| M | cnn_attention | 303 | noisy | 1.00 / 0.98 / 0.98 / 0.97 / 0.96 / 0.95 | 1.00 / 1.01 / 1.01 / 1.00 / 1.00 / 1.00 | 0.992 @ 43 | 1.003 @ 200 | 1.003 | 6.3e-05 | -2.9% |
| R | cnn_attention | 101 | noisy | 1.00 / 0.99 / 0.98 / 0.97 / 0.97 / 0.95 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 / 1.00 | 0.992 @ 122 | 1.000 @ 200 | 1.000 | 1.6e-05 | -2.1% |
| R | cnn_attention | 202 | noisy | 1.00 / 0.99 / 0.98 / 0.98 / 0.96 / 0.96 | 1.00 / 1.00 / 1.01 / 1.00 / 1.00 / 1.00 | 0.994 @ 59 | 1.004 @ 200 | 1.004 | 6.3e-05 | -1.2% |
| R | cnn_attention | 303 | noisy | 1.00 / 0.99 / 0.98 / 0.96 / 0.96 / 0.96 | 1.00 / 1.01 / 1.00 / 1.00 / 1.00 / 1.00 | 0.991 @ 28 | 1.001 @ 200 | 1.001 | 7.8e-06 | -0.5% |

Figures: `retrain_curves_fresh_20261225_144635.{png,pdf}`, `retrain_scatter_fresh_20261225_144635.{png,pdf}`.
