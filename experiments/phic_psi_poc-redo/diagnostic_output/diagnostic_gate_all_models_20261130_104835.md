# Step 0 std_ratio gate applied to all four analysed Round-1 runs

**Generated**: 2026-11-30T10:48+05:00
**Script**: `diagnostic_gate_all_models.py` (auto-generated report, do not hand-edit).

The pre-registration covers `poc_a` and `poc_b` only.
The readings for `tcn` and `cnn_attention` are post hoc and certify nothing.
Criterion: fewer than 10% of the last 40 epochs outside [0.5, 2.0], and |trend| < 0.005 per epoch.

## Controls

Positive control (`mchirp` passes in every run): **PASS**.
Reproduction of `diagnostic_logvar_gate_20260915_101447.md` for `poc_a`/`poc_b`: **PASS**.

| Model | frac. unhealthy | trend/ep | final | Gate |
|---|---|---|---|---|
| poc_a | 0.000 | +0.00003 | 0.976 | PASS |
| poc_b | 0.000 | +0.00030 | 0.964 | PASS |
| tcn | 0.000 | +0.00007 | 0.981 | PASS |
| cnn_attention | 0.000 | -0.00003 | 0.990 | PASS |

## Gate readings

| Model | Head | Covered | frac. unhealthy (gate window) | trend/ep | final | Gate | min / max (all epochs) | epochs outside band | last epoch outside |
|---|---|---|---|---|---|---|---|---|---|
| poc_a | coa_phase | yes | 0.750 | -0.00721 | 0.407 | FAIL | 0.238 / 2.356 | 40 of 80 | 80 |
| poc_a | polarization_angle | yes | 1.000 | +0.00076 | 0.374 | FAIL | 0.290 / 2.553 | 53 of 80 | 80 |
| poc_b | coa_phase | yes | 0.225 | +0.00638 | 0.583 | FAIL | 0.200 / 4.556 | 24 of 80 | 49 |
| poc_b | polarization_angle | yes | 0.850 | -0.00402 | 0.251 | FAIL | 0.170 / 2.519 | 58 of 80 | 80 |
| tcn | coa_phase | no (post hoc) | 0.700 | -0.00631 | 0.405 | FAIL | 0.261 / 2.181 | 42 of 80 | 80 |
| tcn | polarization_angle | no (post hoc) | 0.175 | +0.00497 | 0.661 | FAIL | 0.271 / 3.214 | 20 of 80 | 48 |
| cnn_attention | coa_phase | no (post hoc) | 0.000 | -0.00068 | 0.683 | PASS | 0.683 / 1.316 | 0 of 80 | none |
| cnn_attention | polarization_angle | no (post hoc) | 0.000 | -0.00064 | 0.758 | PASS | 0.555 / 1.579 | 0 of 80 | none |

## Per model (both heads must pass)

- `poc_a` (pre-registered): **FAIL**.
- `poc_b` (pre-registered): **FAIL**.
- `tcn` (post hoc): **FAIL**.
- `cnn_attention` (post hoc): **PASS**.

## Runs

- `poc_a`: `runs/phic_psi_poc_redo_a/20260915_051948/history.csv`
- `poc_b`: `runs/phic_psi_poc_redo_b/20260915_061008/history.csv`
- `tcn`: `runs/phic_psi_redo_tcn/20260915_064106/history.csv`
- `cnn_attention`: `runs/phic_psi_redo_cnn_attention/20260915_054256/history.csv`
