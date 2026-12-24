# Pre-registration: corrected retrain on the combinations 2φc ± 2ψ

**Written**: 2026-12-24 21:54 +05:00, before any training run of this campaign.
**Status**: approved by the author and frozen 2026-12-24 22:44 +05:00, before the first run; dated addenda only.
**Code fixed with it**: `retrain_targets.py`, `retrain_train.py`, `retrain_evaluate.py`, `retrain_run_all.sh`.
The code was wiring-tested with 2-epoch runs on 512 events; those outputs were deleted and support no claim.

## Why

- September's combination runs used an inverted assignment, so they never tested the hypothesis (`combo_sweep_output/`).
- The combination is present in the strain: the best achievable error is 0.890 ± 0.023 rad against 1.571 for chance (`ceiling_output/ceiling_20261224_214506.md`).
- The question is therefore whether these regression networks recover it, and if not, where they lose it.

## Arms

Each arm is the September network with seven heads; only the two periodic targets change.

| Arm | Target | Best achievable MAE (rad) |
|---|---|---|
| H | phase of the H1 signal at merger (L1 as second output) | 0.603 ± 0.017 |
| M | 2φc ± 2ψ with the phase taken at merger, direct heads | 0.800 ± 0.022 |
| R | 2φc ± 2ψ at the dataset's 20 Hz reference, direct heads | 0.890 ± 0.023 |
| P | 2φc ± 2ψ at 20 Hz, built from φc and ψ heads as in September | 0.890 ± 0.023 |

- H is the positive control: it is the plainest phase the strain carries and needs no sky or polarization knowledge.
- P against September's `poc_b` tests the corrected assignment; R against P tests the head construction; M against R tests the 20 Hz reference.
- M's ceiling is only 0.09 rad better than R's, so a large M–R gap in the networks would be a learning difficulty and not missing information.

## Runs

- Noisy (confirmatory): 4 arms × `cnn_attention` and `tcn` × seeds 101, 202, 303 = 24 runs.
- Noise-free (descriptive only): H, M, R × both trunks × seed 101 = 6 runs.
- 80 epochs, batch 128, Adam 1e-3, plateau schedule, λ = 0.01, `min_lr` 1e-6 on both trunks (September had 1e-7 on `cnn_attention`).
- M, R, P weight a combination by 1 where it is the observable one (2φc+2ψ for cos ι ≥ 0, 2φc−2ψ for cos ι < 0) and by sin²ι otherwise.
- A crashed run is restarted with the same seed; no other run is repeated or dropped.

## Test

- Weights with the lowest total validation loss, as in September; 5,000 validation events.
- Quantity: angular MAE on the observable combination of each event (H: the H1 phase).
- Permutation test with 10,000 shuffles, one-sided, per run.
- Six confirmatory cells (M, R, P × two trunks), so α = 0.05/6 = 0.00833; every seed must pass by itself.

**A run recovers the target if** p < α, the margin over chance is at least 0.10 rad, the error does not rise from the low to the mid to the high SNR tercile, and the high tercile alone has a margin of at least 0.10 rad.

## Verdict per cell (arm × trunk)

Applied in this order by `retrain_evaluate.py`:

1. **Uninterpretable**: any seed has mchirp R² < 0.9, or a median output norm over the last 40 epochs outside [0.3, 3.0].
2. **Recovered**: all three seeds recover.
3. **Not reproducible**: only some seeds recover, or only some are significant.
4. **Detected, below the criterion**: all three seeds are significant but not all recover.
5. **Null**: no seed is significant. If H is not recovered on that trunk, the null says nothing about the combination.

The norm check replaces the September `std_ratio` gate, which reads the collapse angle and not the norm.
`circ_r` of the predictions is reported for every run; a null with `circ_r` > 0.9 is described as a collapse.

## Reading the outcome

- **H recovered; M, R, P null**: the networks read the carrier phase but not its sky and polarization geometry.
- **H and M recovered; R and P null**: the 20 Hz reference is what defeats them.
- **R recovered, P null**: the φc/ψ head construction is what defeats them.
- **P recovered**: September's null was caused by the inverted assignment.
- **H null**: these networks do not extract carrier phase at all here, and the paper says only that.
- **R or P recovered on any trunk**: the paper's main claim changes; stop and discuss before writing.
- Any other pattern is reported as it is.

For every cell the paper reports the share of the achievable margin captured, (1.571 − MAE) / (1.571 − ceiling), on the 1,000 events the ceiling used.

## Limits stated in advance

- The validation split also selects the checkpoint and drives the learning-rate schedule; there is no separate test split.
- The ceiling assumes the exact waveform family and priors; it bounds every method on this dataset, not detector data.
- Any further arm (for example fresh noise each epoch, or a longer schedule) is exploratory and labelled so.
