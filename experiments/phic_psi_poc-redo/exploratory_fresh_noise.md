# Exploratory arm: fresh noise every epoch

**Written**: 2026-12-25 13:38 +05:00, before any of its runs; approved by the author as an exploratory test.
**Status**: frozen; dated addenda only.
**Exploratory**: chosen after seeing the registered campaign, so it cannot overturn those verdicts or count as confirmation.

## Question

In the registered campaign `cnn_attention` memorized its 25,000 fixed noisy events and the H1-phase control was not recovered.
Does the control pass when memorizing the noise is impossible, and if so, are the combinations recovered?

## What changes

- Every epoch, each training signal gets the noise of a random training event, with a random circular shift and sign, drawn separately per detector.
- 200 epochs instead of 80, and a plateau patience of 15 instead of 5, because the target is expected to be learned late.
- Everything else, including the stored validation events, is as in `preregistration_retrain.md`.
- The three changes are made together, so an improvement cannot be credited to the noise alone.

## Runs

Arms H, M, R on `cnn_attention`, seeds 101, 202, 303: nine runs, `retrain_run_fresh.sh`.

## Scoring

- Primary: **final-epoch weights**, because the lowest-total-loss rule stopped before the phase was learned in the registered campaign.
- The lowest-total-loss weights are reported alongside.
- The recovery rule, thresholds, gates and verdict order are those of `preregistration_retrain.md`, unchanged.

## Reading

- **H recovered, M or R recovered**: the combination can be learned from noisy strain; the main claim changes, stop and discuss. It would need a confirmatory run to be claimed as more than exploratory.
- **H recovered, M and R null**: the network reads phase in noise but not the combination, on this trunk and training budget.
- **H not recovered**: the paper says that these networks do not extract the phase reliably at this SNR and training-set size.
- Any other pattern is reported as it is.

## Addendum, 2026-12-25 16:20 +05:00: second trunk

Written after the nine `cnn_attention` runs were scored and before any run listed here; approved by the author.
`tcn` partly learned arm M without noise, so it is the trunk most likely to recover the combination and has no passing noisy control yet.

- Runs: arms H, M, R on `tcn`, seeds 101, 202, 303, same settings (200 epochs, patience 15, fresh noise).
- Scoring, thresholds and reading: unchanged; final-epoch weights are primary.
- If M or R is recovered, writing stops and the main claim is discussed again.
- This is the last training of the campaign whatever the outcome.
