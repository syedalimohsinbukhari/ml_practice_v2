# Which combination does the real generator's strain depend on?

**Generated**: 2026-12-23 15:01 +05:00
**Script**: `pycbc_combo_check.py` (auto-generated report, do not hand-edit).
**Setup**: pycbc 2.9.0, IMRPhenomD, m1 = 35.0, m2 = 25.0, f_lower = 20.0 Hz, H1+L1 via `Detector.project_wave`, 6 sky positions, 16-point sweeps, seed 20261223.

Spread ≈ 0: the strain ignores the swept combination; spread ≈ 1: it depends on it.

## Controls

- φc+π/2 alone and ψ+π/2 alone negate the strain (relative change 2): **PASS**.
- Toy model (`curriculum.py`) reproduces combo_A for cos ι > 0.5 and combo_B for cos ι < −0.5: **PASS**.

## Sweep spread per inclination

| ι (rad) | cos ι | pycbc: sweep combo_A | pycbc: sweep combo_B | toy: combo_A | toy: combo_B |
|---|---|---|---|---|---|
| 0.050 | +0.999 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| 0.400 | +0.921 | 1.0000 | 0.0017 | 1.0000 | 0.0017 |
| 0.785 | +0.707 | 0.9996 | 0.0294 | 0.9996 | 0.0294 |
| 1.200 | +0.362 | 0.9768 | 0.2140 | 0.9768 | 0.2140 |
| 1.550 | +0.021 | 0.7358 | 0.6772 | 0.7359 | 0.6771 |
| 2.742 | -0.921 | 0.0017 | 1.0000 | 0.0017 | 1.0000 |
| 3.092 | -0.999 | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| 5.883 | +0.921 | 1.0000 | 0.0017 | 1.0000 | 0.0017 |

## Symmetry shifts on the real generator

Relative strain change ||s' − s|| / ||s||, over all ι above × 3 sky positions.

| Shift | min | max |
|---|---|---|
| φc+π (C2, expect 0) | 5.414e-15 | 7.922e-15 |
| φc+π/2, ψ+π/2 (C2, expect 0) | 4.977e-15 | 7.330e-15 |
| φc+π/2 alone (control, expect 2) | 2.000e+00 | 2.000e+00 |
| ψ+π/2 alone (control, expect 2) | 2.000e+00 | 2.000e+00 |

## Verdicts

- Real generator, cos ι > 0.5: well-constrained combination = **combo_A**.
- Real generator, cos ι < −0.5: well-constrained combination = **combo_B**.
- `config_poc.yaml` trains with `well_constrained_combo: combo_B` for cos ι ≥ 0 (sign-dependent): **INVERTED** relative to the real generator.
- Exact (φc+π) invariance: max relative change 7.922e-15.
- Exact (φc+π/2, ψ+π/2) invariance: max relative change 7.330e-15.
