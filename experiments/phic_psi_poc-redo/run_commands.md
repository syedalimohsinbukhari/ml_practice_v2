# Run Commands — φc/ψ Degeneracy PoC Redo

Every command run (or ready to run) so far, with what it invokes and where it's CPU-safe vs. needs the lab GPU machine. Stages are numbered by **dependency, not by when they were prepared** — a stage number implies its inputs exist, not that every lower-numbered stage must finish first. All commands assume repo root as the working directory. Auto-generated reference — regenerate/extend rather than hand-edit around stale entries; new stages get appended in the same change that runs them.

**Dependency graph** (so nothing below gets run before its inputs exist):

```
Stage 0 (prereq checks)
Stage 1 (standalone validation)
Stage 2 (Round-1 7-arch sweep)
   ├── Stage 2b (redo-completeness checks) — depends ONLY on Stage 2's checkpoints.
   │                                          Independent of the λ-retune arc below;
   │                                          could have run any time after Stage 2.
   └── Stage 3 (Step 0 diagnostic on poc_redo_a/b) — FAILS
        └── Stage 4 (λ=0.05 retune)            — FAILS again
             └── Stage 5 (λ=0.10 retune)       — FAILS, line of attack closed
```

Stage 2b was prepared *after* Stage 5 chronologically (2026-09-16), which is why an earlier revision of this file numbered it "Stage 6" and placed it after Stage 5's table — that numbering implied a dependency on the λ-retune outcome that never existed. Corrected here: Stage 2b's `CONFIGS` dicts all point at `config_baseline.yaml`/`config_poc.yaml`/`config_tcn.yaml`/`config_cnn_attention.yaml` — Stage 2's own λ=0.01 checkpoints — never at `config_lam0{05,10}_retune_*.yaml`. Nothing in Stage 2b needed Stage 3, 4, or 5 to exist first, and nothing in Stage 2b's results bears on the λ-retune verdict either way.

## Stage 0 — Prerequisite checks (CPU-only, ✅ done 2026-09-14)

| Command | Runs / reads | Writes |
|---|---|---|
| `python experiments/phic_psi_poc-redo/prereq_checks.py` | `curriculum.py` (corrected `h_plus`/`h_cross`, `derive_w_iota`), Step 1.1 sign/combo sweep, Step 1.6 histogram (reads `combined_repackaged.hdf`) | `sweep_1_1_ratio_vs_iota.{csv,png,pdf}`, `prereq_checks_output/prereq_checks_<ts>.log` |

Follow-up (✅ done 2026-11-01, added here 2026-12-13 23:46 +05:00):

| Command | Runs / reads | Writes |
|---|---|---|
| `python experiments/phic_psi_poc-redo/curriculum_dip_check.py` | `curriculum.py`; CPU-only test of whether the fitted weight's edge-on dip is a unit artifact | `curriculum_dip_output/curriculum_dip_<ts>.{log,md}` |

## Stage 1 — Standalone validation (CPU-only, ✅ done 2026-09-14)

| Command | Runs / reads | Writes |
|---|---|---|
| `python experiments/phic_psi_poc-redo/validation_script.py` | `transform_utils.py` (`double_angle`, `reconstruct_phic_psi`), `curriculum.py` — 29 synthetic-data checks, no model, no GPU | stdout only (exit code 0/1) |

## Stage 2 — Round-1 full 7-architecture sweep (GPU required, ✅ done 2026-09-15)

Each config was trained individually. `run_full.py` chains train→plot→evaluate for every `config_*.yaml` it discovers — **see the caveat near the bottom before using it again; its glob now matches every stage's configs, not just Stage 2's.**

| Command | Runs | Produces (under `runs/<name>/<timestamp>/`) |
|---|---|---|
| `python experiments/phic_psi_poc-redo/train_poc.py experiments/phic_psi_poc-redo/config_baseline.yaml` | `trainer.py` (`SumDiffTrainer`, mode=baseline), `src/gwml/training/train.py`'s `_build_callbacks` (incl. `PeriodicCheckpoint`) | `history.csv`, `diagnostics.csv`, `best/final/epoch_*.weights.h5`, `transforms.json` |
| `python experiments/phic_psi_poc-redo/train_poc.py experiments/phic_psi_poc-redo/config_poc.yaml` | same, mode=poc (corrected `2φc±2ψ` combo) | same |
| `python experiments/phic_psi_poc-redo/train_poc.py experiments/phic_psi_poc-redo/config_tcn.yaml` | same, mode=baseline, tcn — **identical to `config_baseline.yaml` apart from `name`/`run_dir`** | same |
| `python experiments/phic_psi_poc-redo/train_poc.py experiments/phic_psi_poc-redo/config_cnn_baseline.yaml` | same, cnn_baseline trunk | same |
| `python experiments/phic_psi_poc-redo/train_poc.py experiments/phic_psi_poc-redo/config_cnn_attention.yaml` | same, cnn_attention trunk | same |
| `python experiments/phic_psi_poc-redo/train_poc.py experiments/phic_psi_poc-redo/config_inception_time.yaml` | same, inception_time trunk | same |
| `python experiments/phic_psi_poc-redo/train_poc.py experiments/phic_psi_poc-redo/config_resnet1d.yaml` | same, resnet1d trunk | same |
| `python experiments/phic_psi_poc-redo/plot_poc.py experiments/phic_psi_poc-redo/config_<name>.yaml` | local `scripts/plot_run.py` shim (`plot_history`, `plot_diagnostics`) — CSV-only, no GPU | `history_summary.png`, `diagnostics_summary.png` in the run dir |
| `python experiments/phic_psi_poc-redo/evaluate_poc.py experiments/phic_psi_poc-redo/config_<name>.yaml --split validation` | loads trained weights, `trainer.predict` on real validation data — **GPU/eval work, not run locally** | `metrics_validation.csv`, scatter/residual/logit PNGs |
| *(not a literal command — see the caveat below before ever invoking `run_full.py`)* | `run_full.py` chains the three rows above for every discovered `config_*.yaml`. Its interface takes optional `--split`/`--configs` flags, shown above with bracket notation in earlier revisions of this table — **that bracket notation is not meant to be pasted as-is**: with the brackets stripped it becomes the bare, unscoped invocation the caveat below warns against. | — |

Results: [`NOTES.md`](NOTES.md)'s "Round 1" section — down-select confirmed, central `combo_A`/`combo_B` result flagged UNINTERPRETABLE (see Stage 3). **These four models' checkpoints (`poc_a`, `poc_b`, `tcn`, `cnn_attention`) are also Stage 2b's entire input — nothing downstream of Stage 2 touches them again, so Stage 2b's results and Stage 3's gate both depend on these specific checkpoints staying exactly as they are.**

Note (2026-12-07 10:45 +05:00): `poc_a` and `tcn` are the same configuration (`config_tcn.yaml` differs from `config_baseline.yaml` only in `name`/`run_dir`), so "four models" and "4 certified models" in this file mean four runs of three configurations.

## Stage 2b — redo-completeness checks against the certified 4-model set

**Depends only on Stage 2. Independent of Stages 3–5 (the λ-retune arc) — none of these scripts read `config_lam0{05,10}_retune_*.yaml` or any retune run directory.** Ported from `experiments/phic_psi_poc/` and repointed at this directory's own configs/checkpoints (poc_a, poc_b, tcn, cnn_attention), per explicit instruction: the redo owes the original a full accounting of every check it ran, not just the ones expected to change under the corrected formula. Prepared 2026-09-16, chronologically after Stage 5 finished, but that is an accident of scheduling, not a dependency — nothing here needed Stage 5 (or 3, or 4) to happen first.

### Stage 2b (i) — GPU/eval work (✅ eleven of twelve done 2026-09-18)

Each script CPU-wiring-verified before handoff (config resolution, `best.weights.h5`/`transforms.json` presence, pure-math sanity on synthetic values). No ordering dependency between these scripts — each reads Stage 2's checkpoints independently and writes to its own output directory — **except `perturbation_trace_standalone.py`, noted separately below.**

| Command | Runs | Status |
|---|---|---|
| `python experiments/phic_psi_poc-redo/inclination_stratification.py` | Loads each of the 4 certified models' `best.weights.h5`, predicts on 5,000 validation samples, bins `coa_phase`/`polarization_angle`/`inclination` ang_MAE by face-on/mixed/edge-on `\|cos ι\|` bands | done → [`inclination_output/`](inclination_output/) — no model clears the 0.10 rad floor |
| `python experiments/phic_psi_poc-redo/inclination_control_stratification.py` | Same bands, applied to `mchirp` (known-good, non-angular) as a control on whether the banding itself injects spurious variance | done → [`inclination_output/`](inclination_output/) — small spread, rules out banding artifacts |
| `python experiments/phic_psi_poc-redo/snr_stratification.py` | Same 4 models, ang_MAE binned by SNR tercile instead of inclination (Section E of the original's verification plan) | done → [`snr_output/`](snr_output/) — same null story |
| `python experiments/phic_psi_poc-redo/analyse_predictions.py` | Comprehensive prediction-distribution analysis (Table 4's COLLAPSE grade is the systematic version of this session's scatter-plot mode-collapse check); `.pdf` saving added to all 3 plot functions | done → [`analysis_output/`](analysis_output/) — **confirms `poc_a`/`poc_b` mode collapse** (near-delta-function histograms) |
| `python experiments/phic_psi_poc-redo/diagnostic_checks.py` | 5 of the original's 7 checks (Checks 5/7, tanh-saturation, intentionally omitted — inapplicable, this redo uses `activation="linear"` from day 1); Check 6's gradient chain corrected to include the `tf_double_angle` step the original's version lacked | done → `diagnostic_output/diagnostic_checks_20260916_113913.log` — **gradient chain healthy end-to-end; rules out an implementation bug** |
| `python experiments/phic_psi_poc-redo/bootstrap_ang_mae.py` | Shuffle-null bootstrap significance test (10,000 iterations) on `coa_phase`/`polarization_angle`/`inclination` ang_MAE, all 4 certified models — ungated, broader than `preregistration_lam_retune.md`'s Steps 1–3 | done → [`bootstrap_output/`](bootstrap_output/) — **`coa_phase`/`polarization_angle`: formal null, all 4 models. `inclination`: significant but sub-floor.** |
| `python experiments/phic_psi_poc-redo/rose_plot_residuals.py` | Bare-minimum polar histogram (rose plot) of wrap-aware `pred − true` residual per periodic head/model — a collapsed constant predictor shows as a flat ring, real recovery as a spike near zero. Prompted by a second-opinion review, complementary to the `predicted (unwrapped)` vs. `true` scatter already in use for exactly the heads where that scatter can look "boxed." No styling beyond matplotlib defaults. | done → [`rose_plot_output/`](rose_plot_output/) — confirms the existing read, no surprises. See `NOTES.md`. |
| `python experiments/phic_psi_poc-redo/sky_position_mollweide.py` | Bare-minimum Mollweide plot, one thin line per sample from true to predicted sky position (500 samples/model) — checks whether the ~85–90° mean angular separation already reported is uniformly bad or hides a bimodal (some-good/some-antipodal) pattern. No styling beyond matplotlib defaults. | done → [`sky_mollweide_output/`](sky_mollweide_output/) — **inconclusive, too dense to read.** Superseded by the row below. |
| `python experiments/phic_psi_poc-redo/sky_angular_separation_hist.py` | Histogram + CDF of per-sample angular separation — the direct, legible version of the question `sky_position_mollweide.py` couldn't answer. Uses the canonical `gwml.data.sky_transform` helpers, not a reimplementation. | done → [`sky_mollweide_output/sky_angular_separation.{png,pdf}`](sky_mollweide_output/) — **all 4 models: uniform-on-sphere null shape, no bimodal structure.** Sky localization genuinely uninformative, not a hidden accurate/antipodal mix. |
| `python experiments/phic_psi_poc-redo/bootstrap_sky_separation.py` | Formal shuffle-null bootstrap significance test (10,000 iterations) on `sky_position`'s mean angular separation, all 4 models — same procedure as `bootstrap_ang_mae.py`, closes the descriptive-only caveat left by the histogram above. | done → [`bootstrap_output/`](bootstrap_output/) — **significant for all 4 models; `cnn_attention` clears the 0.10 rad materiality floor (Δ=12.58°, z=+23.23σ) — a genuinely new, unresolved finding.** See `NOTES.md`. |
| `python experiments/phic_psi_poc-redo/snr_stratification_sky_position.py` | SNR-tercile stratification for `sky_position` — the decisive discriminator for `cnn_attention`'s result: monotonic improvement with SNR + high-SNR tercile independently clearing the floor ⇒ real per-sample recovery; floor-clearing but flat/non-monotonic ⇒ population-bias signature. Mirrors `preregistration_lam_retune.md`'s Step 3 exactly. | done → [`snr_output/`](snr_output/) — **`cnn_attention`: REAL-RECOVERY-CONSISTENT** (monotonic across all 3 terciles, high-SNR Δ=+15.53° clears the floor). `poc_a`/`poc_b`/`tcn`: NULL, unchanged. See `NOTES.md`. |

Full synthesis of the first six: `NOTES.md`'s 2026-09-18 entry. The rose plot, Mollweide plot, and its angular-separation-histogram replacement are exploratory follow-ups from a second-opinion review — see `NOTES.md`'s "second-opinion review" entry and its rose-plot/Mollweide results entry for why they were added and what they found.

**Stage 2b(i): eleven of twelve scripts done.** Only `perturbation_trace_standalone.py final` remains, parked per its own calibration-failure rule. The `cnn_attention`/`sky_position` thread is closed — REAL-RECOVERY-CONSISTENT, the first result in this investigation to pass every check this repo's discipline requires of a positive finding.

**⚠ `perturbation_trace_standalone.py` has a real internal ordering requirement — run `early` before trusting `final`, not either-or:**

| Order | Command | Purpose | Must pass before trusting the next step |
|---|---|---|---|
| 1 | `python experiments/phic_psi_poc-redo/perturbation_trace_standalone.py early` | Fresh init + ~1 epoch warmup, then the trace — **calibrates the instrument itself** | mchirp must read **DIRECTIONAL**. Per this repo's positive-control rule (CLAUDE.md: "a probe whose positive control fails at the stage under test is untrusted") and the script's own docstring: if mchirp reads AMBIGUOUS/OSCILLATORY even under fresh-init calibration, the trace methodology is unsound and step 2's table must not be used for anything. **Run 2026-09-18 → [`perturbation_trace_output/`](perturbation_trace_output/): FAILED — mchirp reads AMBIGUOUS for all 4 models.** |
| 2 | `python experiments/phic_psi_poc-redo/perturbation_trace_standalone.py` (defaults to `final`) | Traces the converged Stage 2 checkpoints — the actual question (is coa_phase/polarization_angle directional-but-slow, or oscillating around a constant?) | **Not run** — step 1's calibration failed on its own terms, so per this table's own rule `final` is not run and its output would be untrusted anyway. See `NOTES.md`'s recommendation: the central question is already answered with high confidence by the other five Stage 2b(i) results; `final` is only worth running after the classifier's thresholds are recalibrated, which is unstarted follow-up work, not a quick rerun. |

Reruns and re-plots after 2026-09-18 (added here 2026-12-13 23:46 +05:00):

| Command | Runs / reads | Status |
|---|---|---|
| `python experiments/phic_psi_poc-redo/inclination_stratification.py` (rerun) | GPU; adds the predicted-vs-true inclination scatter | done 2026-09-23 → `inclination_output/inclination_{stratification,scatter}_20260923_132228.*`; tables identical to the 2026-09-16 run |
| `python experiments/phic_psi_poc-redo/analyse_predictions.py` (rerun) | GPU; sky metric fixed, all 5,000 validation samples | done 2026-10-19 → `analysis_output/analysis_report_20261019_125442.md`, supersedes the 2026-09-16 report's sky table |
| `python experiments/phic_psi_poc-redo/heatmap_throwaway.py` | CPU; re-plot from the saved CSVs | done → `heatmap_throwaway_output/` |
| `python experiments/phic_psi_poc-redo/histogram_throwaway.py dump`, then `plot` | `dump` on GPU, `plot` on CPU | done → `histogram_throwaway_output/` (`polarization_angle`) |

Checks 4 and 6 of `diagnostic_checks.py` use `config_poc.yaml` only, so the gradient trace covers `poc_b` and not the other three runs.

### Stage 2b (ii) — CPU-only, done 2026-09-16

| Command | Runs | Status |
|---|---|---|
| `python experiments/phic_psi_poc-redo/plot_certified_memorization.py` | Reads `history.csv` for all 4 down-select-confirmed models (no GPU) — train-vs-val circular loss, adapted from the original's 2-model "certified" version since this redo hasn't certified a null on anything | **done** → [`diagnostic_output/four_models_train_val_loss.{png,pdf}`](diagnostic_output/) — found `cnn_attention` train/val divergence (memorization), see `NOTES.md` |

Every original `.py` check now has a redo counterpart (`bootstrap_ang_mae.py` ported 2026-09-16, closing the last gap) except the per-λ training-launcher wrapper scripts, which the redo's own config-based `train_poc.py` workflow already covers directly.

## Stage 3 — Step 0 diagnostic (CPU-only, ✅ done 2026-09-15)

Depends on Stage 2's `poc_redo_a`/`poc_redo_b` checkpoints specifically (reads their `history.csv`, no model loading). Independent of Stage 2b.

| Command | Reads | Writes |
|---|---|---|
| `python experiments/phic_psi_poc-redo/diagnostic_logvar_gate.py` | `runs/phic_psi_poc_redo_{a,b}/<latest>/history.csv` only — no model loading | `diagnostic_output/diagnostic_logvar_gate_<ts>.{log,md}`, `diagnostic_output/logvar_gate_trajectories.{png,pdf}` |

Result: gate **FAILS** on both heads, both runs → UNINTERPRETABLE, not NULL. Full numbers in [`NOTES.md`](NOTES.md).

Post hoc (✅ done 2026-11-30, outside the pre-registration):

| Command | Reads | Writes |
|---|---|---|
| `python experiments/phic_psi_poc-redo/diagnostic_gate_all_models.py` | `history.csv` of the four analysed Round-1 runs (pinned timestamps) — no model loading | `diagnostic_output/diagnostic_gate_all_models_<ts>.{log,md,png,pdf}` |

Result: `cnn_attention` passes on both heads; `poc_a`, `poc_b` and `tcn` fail. Certifies nothing; see [`NOTES.md`](NOTES.md).

## Stage 4 — λ=0.05 retune (GPU required, ✅ done 2026-09-15)

Depends on Stage 3's FAIL verdict. Criterion fixed in [`preregistration_lam_retune.md`](preregistration_lam_retune.md) before these commands were ever run.

| Command | Runs | Status |
|---|---|---|
| `python experiments/phic_psi_poc-redo/train_poc.py experiments/phic_psi_poc-redo/config_lam005_retune_b.yaml` | `trainer.py`, mode=poc, `magnitude_penalty_lambda=0.05` — **primary test** | done → `runs/phic_psi_lam005_retune_b/20260915_154203` |
| `python experiments/phic_psi_poc-redo/train_poc.py experiments/phic_psi_poc-redo/config_lam005_retune_a.yaml` | same, mode=baseline — **required control** | done → `runs/phic_psi_lam005_retune_a/20260915_175801` |
| `python experiments/phic_psi_poc-redo/diagnostic_logvar_gate.py` (rerun) | `ROUNDS` dict includes `λ=0.05 (retune)` → `runs/phic_psi_lam005_retune_{a,b}/` alongside λ=0.01 for context; last entry in `ROUNDS` is the round OVERALL VERDICT is computed for | done — **FAIL, all four readings.** Still UNINTERPRETABLE. See `NOTES.md`. |

Gate failed again at λ=0.05 → `config_lam010_retune_{a,b}.yaml` (Stage 5, below) is the pre-registered fallback.

## Stage 5 — λ=0.10 retune (GPU required, ✅ done 2026-09-16 — last round, line of attack closed)

Depends on Stage 4's FAIL verdict. Last λ value `preregistration_lam_retune.md`'s fallback order commits to.

| Command | Runs | Status |
|---|---|---|
| `python experiments/phic_psi_poc-redo/train_poc.py experiments/phic_psi_poc-redo/config_lam010_retune_b.yaml` | `trainer.py`, mode=poc, `magnitude_penalty_lambda=0.10` — **primary test** | done → `runs/phic_psi_lam010_retune_b/20260915_181803` |
| `python experiments/phic_psi_poc-redo/train_poc.py experiments/phic_psi_poc-redo/config_lam010_retune_a.yaml` | same, mode=baseline — **required control** | done → `runs/phic_psi_lam010_retune_a/20260916_020049` |
| `python experiments/phic_psi_poc-redo/diagnostic_logvar_gate.py` (rerun, `ROUNDS` extended with `"λ=0.10 (retune)"`) | same Step 0 gate | done — **FAIL, 3 of 4 readings.** Verdict: λ alone insufficient, post-formula-fix. See `NOTES.md`. |

**Gate failed at λ=0.10 → per the preregistration's own Step 0 section: "λ alone insufficient for this architecture/head, post-formula-fix."** No further λ value is authorized. The one reading that did pass (`lam010_retune_b`/coa_phase) was checked against its training-time scatter plots (`runs/phic_psi_lam010_retune_b/20260915_181803/scatter/epoch_{0005,0080}.png`, already written by the training run, no extra GPU work) and found to be a std_ratio false-positive — a mode-collapsed constant output, not real per-sample learning. See `NOTES.md`'s 2026-09-16 correction for detail. This closes the λ-retune line of attack; Steps 1–3 never ran.

## Paper figures and tables (CPU-only, updated 2026-12-14 10:37 +05:00)

Run in this order; the last command changes nothing and must print `in sync`.

| Command | Reads | Writes |
|---|---|---|
| `python experiments/phic_psi_poc-redo/scripts/make_tables.py` | pinned `runs/*/history.csv` and the `analysis_output/`, `bootstrap_output/`, `snr_output/`, `diagnostic_output/` reports | `tables_output/generated/tab_*.tex`, `thesis/tab_{gate_full,snr,edge}.tex`, `tables_output/tables_<ts>.{log,md}` |
| `python experiments/phic_psi_poc-redo/scripts/sync_paper_assets.py` | `scripts/paper_registry.yaml` and the files it lists | figures and `generated/` tables in `../gw_research_paper` |
| `python experiments/phic_psi_poc-redo/scripts/sync_paper_assets.py --check` | the same, plus the paper's `.tex` files | nothing; exit 1 if anything is out of sync |

## Relabelled scalar scatter figures (added 2026-12-14 11:30 +05:00; ✅ run 2026-12-14 11:44 +05:00)

| Command | Where | Writes |
|---|---|---|
| `python experiments/phic_psi_poc-redo/replot_scalar_scatter.py dump` | GPU machine (inference) | `analysis_output/scalar_predictions_20261019_125442.npz` |
| `python experiments/phic_psi_poc-redo/replot_scalar_scatter.py plot` | CPU | `analysis_output/scatter_{mchirp,merger_time,snr}_20261019_125442.{png,pdf}` |

Then run `scripts/sync_paper_assets.py` and its `--check`.

## Post-audit checks (added 2026-12-23 15:10 +05:00)

| Command | Where | Writes |
|---|---|---|
| `../ml-gw-search/.venv/bin/python experiments/phic_psi_poc-redo/pycbc_combo_check.py` | CPU, needs pycbc (✅ run 2026-12-23 15:10) | `pycbc_combo_check_output/pycbc_combo_check_<ts>.{log,md}` |
| `../ml-gw-search/.venv/bin/python experiments/phic_psi_poc-redo/combo_sweep.py` | CPU, needs pycbc (✅ run 2026-12-24 21:17) | `combo_sweep_output/combo_sweep_<ts>.{log,md,csv,png,pdf}` |
| `../ml-gw-search/.venv/bin/python experiments/phic_psi_poc-redo/ceiling_prepare.py 1000 20000` | CPU, needs pycbc (✅ run 2026-12-24 21:21) | `ceiling_output/inputs.npz` (git-ignored) |
| `python experiments/phic_psi_poc-redo/ceiling_posterior.py 1000 21` | GPU, after `ceiling_prepare.py` (✅ run 2026-12-24 21:45) | `ceiling_output/ceiling_<ts>.{log,md}`, `ceiling_events_<ts>.npz` |
| `../ml-gw-search/.venv/bin/python experiments/phic_psi_poc-redo/retrain_targets.py` | CPU, needs pycbc (✅ run 2026-12-24 21:45) | `retrain_output/targets.npz` |
| `setsid nohup bash experiments/phic_psi_poc-redo/retrain_run_all.sh > /dev/null 2>&1 &` | both GPUs (✅ finished 2026-12-25 03:23; the same command resumes an interrupted queue) | `runs/phic_psi_retrain/`, `retrain_output/logs/` |
| `python experiments/phic_psi_poc-redo/retrain_evaluate.py` | GPU (✅ run 2026-12-25 03:23; `--weights final` run 03:27, exploratory) | `retrain_output/retrain_eval_<ts>.{log,md,csv}`, `retrain_predictions_<ts>.npz` |
| `python experiments/phic_psi_poc-redo/retrain_trajectories.py` | CPU (✅ run 2026-12-25 03:27) | `retrain_output/retrain_eval_trajectories_<ts>.{log,md}`, `retrain_curves_<ts>`, `retrain_scatter_<ts>` |
| `setsid nohup bash experiments/phic_psi_poc-redo/retrain_run_fresh.sh > /dev/null 2>&1 &` | both GPUs (✅ finished 2026-12-25 14:43; the same command resumes an interrupted queue) | `runs/phic_psi_retrain_fresh/`, `retrain_output/logs_fresh/` |
| `python experiments/phic_psi_poc-redo/retrain_evaluate.py --root runs/phic_psi_retrain_fresh --weights final` | GPU (✅ run 2026-12-25 14:43, and without `--weights final` 14:44); then `retrain_trajectories.py --fresh` (CPU, 14:46) | `retrain_output/retrain_eval_fresh_final_<ts>.{log,md,csv}` |
| `CUDA_VISIBLE_DEVICES= python experiments/phic_psi_poc-redo/fresh_noise_check.py` | CPU (✅ run 2026-12-25 16:20 +05:00) | `retrain_output/retrain_eval_fresh_noise_check_<ts>.{log,md}` |
| `retrain_run_fresh.sh` again, now with `tcn` | both GPUs (✅ finished 2026-12-25 22:30 +05:00; scored with the two commands above at 22:31–22:36) | `runs/phic_psi_retrain_fresh/*_tcn_*` |
| `CUDA_VISIBLE_DEVICES= python experiments/phic_psi_poc-redo/audit_items_check.py` | CPU (✅ run 2026-12-25 18:31 +05:00) | `audit_items_output/audit_items_<ts>.{log,md}` |
| `python experiments/phic_psi_poc-redo/scripts/trace_paper_numbers.py` | CPU (✅ run 2026-12-25 18:39 +05:00; rerun after every paper edit) | `paper_trace_output/paper_trace_<ts>.{log,md}` |
| `python experiments/phic_psi_poc-redo/scripts/trace_paper_numbers.py --chapter` | CPU (✅ run 2026-12-26 06:05 +05:00; rerun after every chapter edit) | `paper_trace_output/chapter_trace_<ts>.{log,md}` |
| `python experiments/phic_psi_poc-redo/scripts/chapter_tex_to_md.py` | CPU (✅ run 2026-12-26 06:05 +05:00; rerun after every edit of the chapter `.tex`) | `thesis/chapter_phic_psi_degeneracy.md` |
| `CUDA_VISIBLE_DEVICES= python experiments/phic_psi_poc-redo/two_answer_check.py` | CPU (✅ run 2026-12-26 01:06 +05:00) | `two_answer_output/two_answer_<ts>.{log,md}` |
| `CUDA_VISIBLE_DEVICES= PYTHONPATH=src:experiments/phic_psi_poc-redo python experiments/phic_psi_poc-redo/collapse_example.py` | CPU, about 3 min (✅ run 2026-12-25 19:51 +05:00) | `collapse_output/collapse_<ts>.{log,md}`, `collapse_predictions_<ts>.npz` |
| `CUDA_VISIBLE_DEVICES= python experiments/phic_psi_poc-redo/paper_figures.py` | CPU (✅ run 2026-12-25 19:55 +05:00; rerun after new scoring, then sync) | `paper_figures_output/fig_*.{pdf,png}`, `paper_figures_<ts>.{log,md}` |
| `python experiments/phic_psi_poc-redo/combo_bootstrap.py` | GPU machine (inference, four runs; ✅ run 2026-12-24 16:52) | `combo_bootstrap_output/combo_bootstrap_<ts>.{log,md}`, `combo_predictions_<ts>.npz` |
| `python experiments/phic_psi_poc-redo/inclination_cos_eval.py` | GPU machine (inference, four runs; ✅ run 2026-12-24 16:53) | `inclination_output/inclination_cos_<ts>.{log,md}`, `inclination_cos_scatter_<ts>.{png,pdf}`, `inclination_cos_predictions_<ts>.npz` |

Both GPU scripts read the Round-1 checkpoints through `latest_run_dir`, like every Stage 2b script, and check that they reproduce the 2026-09-16 individual-angle numbers; a mismatch is flagged in the report.

## ⚠ Caveat: `run_full.py`'s default glob now matches every stage's configs, not just Stage 2's

`run_full.py` with no `--configs` flag discovers every `config_*.yaml` in this directory — Stage 2's original seven, plus all four `config_lam0{05,10}_retune_{a,b}.yaml`. Running it bare again would retrain **everything**, and the blast radius is wider than just "wastes GPU time on already-done configs":

- Retraining Stage 2's `config_baseline.yaml`/`config_poc.yaml`/`config_tcn.yaml`/`config_cnn_attention.yaml` would create new, later run directories under the same `run_dir` base. Every Stage 2b script and Stage 3's `diagnostic_logvar_gate.py` resolve their target checkpoint via `latest_run_dir(cfg)` — a bare rerun would silently redirect all of them at the new checkpoint, invalidating every number already reported against the original 2026-09-15 Round-1 checkpoints (including the `cnn_attention` memorization finding, which is specific to that exact checkpoint) without any error or warning.
- Retraining the λ-retune configs would similarly invalidate Stage 3/4/5's recorded verdicts.

Use `--configs` to scope it explicitly, e.g.:

```bash
# Stage 5 only:
python experiments/phic_psi_poc-redo/run_full.py --configs "experiments/phic_psi_poc-redo/config_lam010_retune_*.yaml"
```

or invoke `train_poc.py` directly per-config (as tabulated above) rather than through `run_full.py`. Do not run it bare unless the explicit intent is to regenerate every checkpoint this document's stages depend on.
