# φc/ψ Degeneracy PoC — Redo — Running Notes

Companion to [`redo_procedure.md`](redo_procedure.md) (step-by-step plan) and [`formulae_reference.md`](formulae_reference.md) (exact math). The original investigation at `experiments/phic_psi_poc/` used the wrong combo formula (`φc±2ψ`); this redo uses the corrected `2φc±2ψ` (see `experiments/phic_psi_poc/diagnostic_log.md`'s 2026-09-09 dated entry for the full evidence chain). Original preserved untouched, and separately snapshotted on `archive/phic-psi-poc-v1`.

## Setup

- **Branch:** `poc/phic-psi-degeneracy-redo` (off `master`)
- **Created:** 2026-09-13
- **Goal:** redo the φc/ψ degeneracy PoC under the corrected combo formula; determine whether the original's null result (network learns nothing) still holds, or whether it was an artifact of testing the wrong target.

## Step 1 — Prerequisite checks (2026-09-14)

Ran `prereq_checks.py` at full resolution (n_sky=200, n_iota_sweep=50/regime, n_iota_w=200, n_boot=5000 — same settings as the original's own run). CPU-only, completed in ~3 minutes (faster than the original's 30–70 min estimate — likely machine/load-dependent, not a methodology difference). Full output: [`prereq_checks_output/prereq_checks_20260914_160834.log`](prereq_checks_output/prereq_checks_20260914_160834.log).

### Step 1.1 — Sign/combination check ✓

- **Harness self-check passed**: `(R,δ)` constant at ι=0 along `2φc+2ψ=const` lines, max std(R)=1.16e-14, max std(δ)=5.87e-16 — essentially machine precision, confirms the corrected A.5 formula is implemented correctly before trusting anything downstream.
- **Sign flip: YES** — same qualitative structure as the original (well-constrained label depends on sign(cos ι)):
  - **cos ι > 0** (ι=π/4): well-constrained = **combo_B** (2φc−2ψ), ratio = **1.17×**, 95% CI = **[1.11, 1.24]**.
  - **cos ι < 0** (ι=3π/4): well-constrained = **combo_A** (2φc+2ψ), ratio = **1.19×**, 95% CI = **[1.12, 1.26]**.
- **Significance: YES for both regimes** — 95% CI excludes 1.0 in both. This is a materially different outcome from the original investigation, whose equivalent check (`experiments/phic_psi_poc/results.md`, rev3) found ratios of similar magnitude (~1.2×) that were *not* statistically distinguishable from 1.0 in the same reference-point test (only the deeper ι-sweep + bootstrap in that investigation's rev3 established significance). Here, even the simple two-point reference check clears significance directly.
- **ι-sweep trend** (100 points, both sign regimes): ratio grows toward face-on and shrinks toward edge-on in both regimes, exactly the physics-predicted shape — from ~1.6× near ι≈0.05 down to ~1.05–1.07× near ι≈π/2, mirrored on the cos ι<0 side. Matches the original's qualitative trend, with a similar peak magnitude (original: ~1.6× at ι≈0.1; here: ~1.6–1.65× near the same range) but a materially stronger, now-significant baseline.
- **Decision: `well_constrained_combo: combo_B`, `sign_dependent_combo: true`** — same config shape the original settled on (Step 1.1 rev2/rev3), now on firmer statistical footing given both reference points clear significance directly rather than needing the full bootstrap/sweep apparatus to establish it.

Sweep data: [`sweep_1_1_ratio_vs_iota.csv`](sweep_1_1_ratio_vs_iota.csv), [`sweep_1_1_ratio_vs_iota.png`](sweep_1_1_ratio_vs_iota.png), [`sweep_1_1_ratio_vs_iota.pdf`](sweep_1_1_ratio_vs_iota.pdf).

### Step 1.2 — Curriculum weight derivation ✓

- Same recipe as the original (Jacobian condition-number sweep → linear interpolation on cos²ι), now against the corrected A.5 antenna-pattern model.
- `w(cos²ι=1) = 0.0000` (face-on, fully suppressed — same as original).
- `w(cos²ι=0) = 0.1416` (edge-on) — close in magnitude to the original's 0.1212 (both well below the naive `1−cos²ι` default's edge-on value of 1.0), same qualitative shape (peaks at intermediate ι, ~0.9956 near ι≈0.789 here vs. the original's similar intermediate-peak behavior).
- **Decision: use `w_iota_default` (1−cos²ι) for the first training runs**, same reasoning as the original — the empirical fit's low edge-on asymptote may be real physics or a harness artifact either way; the default is the safer choice for a first go/no-go pass. Can switch to the fitted curve later if warranted.

### Step 1.3–1.5 — carried over unchanged, not re-run

Data representation, true-inclination batch access, and the static per-sample curriculum mechanism are not formula-dependent — see `redo_procedure.md` §1.3–1.5 for why these are cited from the original rather than re-verified.

### Step 1.6 — cos ι histogram ✓

- Face-on fraction (|cos ι| > 0.9): **28.7%**
- Edge-on fraction (|cos ι| < 0.5): **32.7%**
- Identical to the original's Step 1.6 result (same dataset, not formula-dependent) — population is well-mixed, no statistical power concern. Proceed.

## Design decisions (redo)

| Decision | Rationale |
|---|---|
| `well_constrained_combo: combo_B`, `sign_dependent_combo: true` | Step 1.1 (redone, 2026-09-14): significant sign-dependent effect, both regimes clear 95% CI |
| `w_iota_default` (1−cos²ι) for first runs | Step 1.2 (redone): same reasoning as original — empirical fit's edge-on asymptote ambiguous, default is the safer first pass |
| `activation="linear"` for PERIODIC heads, from run 1 | Known root cause (tanh saturation), established in the original investigation (`diagnostic_log.md` Run 3) — not rediscovered |
| `magnitude_penalty_lambda=0.01`, from run 1 | Known root cause (normalize_unit gradient pathology), established in the original (`tanh_to_linear_postmortem.md`, Run 6) — not rediscovered |
| `checkpoint_every_n=10` | New: satisfies CLAUDE.md's periodic-checkpoint requirement from the start (`src/gwml/training/callbacks.py`'s `PeriodicCheckpoint`) |
| Full 7-architecture Round-1-equivalent sweep | Per explicit instruction — redo the full down-select rather than assume the original's 4-model certified set still holds |

## Round 1 — full 7-architecture sweep, first result under corrected formula (2026-09-15)

All 7 configs trained on the lab GPU machine (80 epochs each). Runs (latest timestamp used where a config was rerun):

| Config | run_dir | val_r2_mchirp | val_r2_merger_time | val_r2_snr | φc/ψ signal (val, last-10 mean) |
|---|---|---|---|---|---|
| `config_baseline.yaml` (Run A, tcn) | `phic_psi_poc_redo_a/20260915_051948` | 0.961 | 0.916 | 0.787 | coa_phase=1.0155, pol_angle=1.0009 |
| `config_poc.yaml` (Run B, tcn) | `phic_psi_poc_redo_b/20260915_061008` | 0.960 | 0.921 | 0.785 | **combo_A=0.9999, combo_B=0.9895** |
| `config_tcn.yaml` | `phic_psi_redo_tcn/20260915_064106` | 0.961 | 0.919 | 0.790 | coa_phase=1.0093, pol_angle=1.0069 |
| `config_cnn_baseline.yaml` | `phic_psi_redo_cnn_baseline/20260915_054959` | 0.833 | 0.818 | 0.699 | coa_phase=1.0081, pol_angle=0.9995 |
| `config_cnn_attention.yaml` | `phic_psi_redo_cnn_attention/20260915_054256` | 0.922 | 0.904 | 0.720 | coa_phase=1.0012, pol_angle=1.0088 |
| `config_inception_time.yaml` | `phic_psi_redo_inception_time/20260915_055532` | 0.906 | **0.000** | 0.712 | coa_phase=1.0084, pol_angle=0.9940 |
| `config_resnet1d.yaml` | `phic_psi_redo_resnet1d/20260915_063256` | 0.897 | 0.870 | 0.757 | coa_phase=1.0063, pol_angle=1.0037 |

### Down-select re-validation — original 4-model certified set holds

Cross-checked against the original's own post-tanh-fix numbers (the closest apples-to-apples comparison, per its 2026-07-24 consistency-audit note): `cnn_baseline` mchirp/merger_time here (0.833/0.818) match the original's post-fix figures (≈0.83/0.82) almost exactly; `inception_time` merger_time here (0.000) matches the original's (≈+0.0001) almost exactly. This is a strong internal-consistency signal — the redo's baseline-mode pipeline reproduces the same architecture-level behavior the original found, on the same held-out weaknesses.

**Conclusion: the original 4-model certified set (poc_a, poc_b, tcn, cnn_attention) still holds.** `cnn_baseline` and `inception_time` remain measurably weaker (inception_time still cannot learn `merger_time` at all — an architecture limitation, not a formula artifact, reproduced independently here). `resnet1d` is intermediate (0.897/0.870/0.757) but doesn't clear tcn/cnn_attention. Carrying forward poc_a(tcn baseline)/poc_b(tcn poc)/tcn/cnn_attention for any further phase is justified by fresh evidence, not assumed.

### ⚠ Central result: the corrected combo formula does not, on its own, produce learning

`config_poc.yaml` (Run B, TCN, `2φc+2ψ`/`2φc−2ψ`) is the run that actually exercises the corrected formula. **`circular_loss_combo_A`/`circular_loss_combo_B` stay flat at ~0.98–1.01 across all 80 epochs, both train and validation** — full trajectory checked (min/max/mean/last-10-mean), no hidden mid-training excursion. Positive controls in the *same run* confirm this isn't a broken harness (mchirp R²=0.960, merger_time R²=0.921, snr R²=0.785 — all healthy).

**Directly compared against the original's equivalent run** (`runs/archive_phic_psi_poc_v1/phic_psi_poc_b/20260720_213202`, wrong formula `φc+2ψ`/`φc−2ψ`, Run 7, λ=0.01): `val_circular_loss_combo_A/B` last-10 means there were **0.9989/0.9913** — essentially indistinguishable from this redo's **0.9999/0.9895**. Fixing the combo formula did not change the outcome.

**This does not confirm the degeneracy is fundamental — it specifically fails to confirm the hypothesis that the original's null result was an artifact of testing the wrong combo pair.** Two things are worth flagging as not yet ruled out, both direct parallels to open threads the original investigation had to chase down before it could trust its own null result:

- **std_ratio for the raw coa_phase/polarization_angle vectors settles low** (val last-10 means: coa_phase≈0.64, polarization_angle≈0.25 — see `runs/phic_psi_poc_redo_b/20260915_061008/history.csv`), well below the healthy ~1.0 band, despite `magnitude_penalty_lambda=0.01` being active from epoch 0. The original hit exactly this kind of std_ratio pathology for specific head/model combinations and needed a dedicated λ-retune investigation (Runs 8–9b) before treating the result as interpretable — that diagnostic discipline (the `preregistration_lam_retune.md`-style Step-0 interpretability gate) hasn't been applied to this redo run yet.
- **The uncertainty weights are climbing, not the loss**: `weight_combo_A`/`weight_combo_B` (=exp(−log_var)) rise from ~1.1 to ~1.36 over training while circular loss never moves — the trainer is growing *more confident* in heads that aren't learning. This is the same log_var-runaway pattern `diagnostic_checks.py`'s Check 3 (`check_logvar_trajectory`) was built to catch in the original investigation.

**Verdict at this stage: UNINTERPRETABLE, not NULL** — same distinction the original's own preregistration framework insisted on (a std_ratio/log_var gate failing means the result can't be read as evidence either way yet, not that it's evidence of no learning). Next step, mirroring the original's own methodology rather than skipping ahead of it: run the redo's diagnostic/log_var-trajectory checks and, if the gate fails, a λ-retune pass, before drawing any conclusion about whether the corrected degeneracy hypothesis holds.

## Step 0 diagnostic — std_ratio gate result: FAIL, UNINTERPRETABLE (2026-09-15)

Ran [`diagnostic_logvar_gate.py`](diagnostic_logvar_gate.py) — the Step 0 gate from `experiments/phic_psi_poc/preregistration_lam_retune.md`, thresholds copied verbatim (`[0.5,2.0]` healthy band, <10% of last 40 epochs unhealthy, trend within ±0.005/ep). CPU-only, reads `history.csv` only, no model loading. Full output: [`diagnostic_output/diagnostic_logvar_gate_20260915_101447.{log,md}`](diagnostic_output/), [`diagnostic_output/logvar_gate_trajectories.{png,pdf}`](diagnostic_output/).

**Mechanical verdict: GATE FAILS on both heads, for both `poc_redo_b` (poc mode) and `poc_redo_a` (baseline mode):**

| Run | Head | frac unhealthy (last 40 ep) | trend/ep | final std_ratio | Gate |
|---|---|---|---|---|---|
| poc_redo_b | coa_phase | 0.225 | +0.00638 | 0.583 | FAIL |
| poc_redo_b | polarization_angle | 0.850 | −0.00402 | 0.251 | FAIL |
| poc_redo_a | coa_phase | 0.750 | −0.00721 | 0.407 | FAIL |
| poc_redo_a | polarization_angle | 1.000 | +0.00076 | 0.374 | FAIL |

**Per `preregistration_lam_retune.md`'s own decision table: `phic_psi_poc_redo_b`'s flat `circular_loss_combo_A`/`combo_B` result is UNINTERPRETABLE, not a confirmed null.** `|v|`-space (the raw φc/ψ vectors) hasn't stabilized under `magnitude_penalty_lambda=0.01`, so the flat loss can't yet be trusted as evidence the corrected formula fails too.

**Correction to the 2026-09-15 Round-1 write-up above:** that entry flagged `weight_combo_A`/`weight_combo_B` as "still climbing" as a second red flag. This script checked it mechanically (same late-window trend test) and that read doesn't hold up: `late_trend` for both is ≈+0.0003–0.0004, well inside the same ±0.005/ep threshold — the weight rises early (epochs 0–~10) then plateaus, it is *not* still rising in the diagnostic window. Leaving the original entry as written (frozen, dated) rather than editing it, per this repo's convention — this paragraph is the correction of record.

**New finding worth the emphasis it deserves: the SAME gate failure shows up in `poc_redo_a` (baseline mode), which never touches the combo transform at all.** This points at something upstream of the corrected-formula question entirely — most likely `magnitude_penalty_lambda=0.01` simply being insufficient for TCN at this head/mode combination, matching the original's *own* finding almost exactly ("tcn coa_phase still declining at λ=0.01, Run 7") before it needed a dedicated λ-retune (Runs 8–9b) to even attempt an interpretable read. The redo inherited this same open problem by keeping λ=0.01 "from day 1" rather than rediscovering it — expected, not a new bug, but it means the gate failure is very unlikely to be specific to the formula fix.

**Next: a λ-retune pass, mirroring the original's Runs 8–9b**, pre-registering the criterion first (same discipline `preregistration_lam_retune.md` itself insists on) before running it — not deciding the threshold after seeing results.

## λ=0.05 retune — Step 0 gate result: FAIL again, UNINTERPRETABLE (2026-09-15)

`config_lam005_retune_b.yaml`/`config_lam005_retune_a.yaml` trained on the lab GPU machine (80 epochs each, same seed/schedule as Round 1). Runs: `phic_psi_lam005_retune_b/20260915_154203`, `phic_psi_lam005_retune_a/20260915_175801`. Reran [`diagnostic_logvar_gate.py`](diagnostic_logvar_gate.py) with the `ROUNDS` dict extended to include this round (script already had the entry from day 1). Full output: [`diagnostic_output/diagnostic_logvar_gate_20260915_145042.{log,md}`](diagnostic_output/), plots updated in place at [`diagnostic_output/logvar_gate_trajectories.{png,pdf}`](diagnostic_output/).

**Mechanical verdict: GATE FAILS on all four readings again, at 5x the original penalty:**

| Run | Head | frac unhealthy (last 40 ep) | trend/ep | final std_ratio | Gate |
|---|---|---|---|---|---|
| lam005_retune_b | coa_phase | 1.000 | +0.00093 | 0.315 | FAIL |
| lam005_retune_b | polarization_angle | 0.725 | +0.00679 | 0.531 | FAIL |
| lam005_retune_a | coa_phase | 0.350 | −0.00561 | 0.522 | FAIL |
| lam005_retune_a | polarization_angle | 0.425 | +0.00383 | 0.572 | FAIL |

**Per `preregistration_lam_retune.md`'s own decision table: still UNINTERPRETABLE, not NULL.** The gate did not clear at λ=0.05 for either the primary run or its control — `poc_redo_b`'s `combo_A`/`combo_B` result cannot yet be read as evidence in either direction. Worth noting for the record: `lam005_retune_a`'s (control) frac-unhealthy numbers did improve somewhat over its own λ=0.01 baseline (coa_phase 0.750→0.350, polarization_angle 1.000→0.425) — the penalty is doing *something* — but neither head clears the <10% threshold, and `lam005_retune_b`'s coa_phase is worse on frac-unhealthy (0.225→1.000) even though its final std_ratio and trend aren't dramatically different. Not a case for reading tea leaves on partial improvement — the gate is binary per the preregistration, and it fails.

**Per the preregistration's pre-committed fallback order ("Gate fails at λ=0.05 → try λ=0.10 before drawing any conclusion"): built and CPU-verified `config_lam010_retune_b.yaml`/`config_lam010_retune_a.yaml`** (same structure, `magnitude_penalty_lambda: 0.10`, both wiring-checked end-to-end — forward pass, loss, gradient step, no `None` grads). This is the last fallback step the preregistration commits to; if it also fails, the preregistration's own instruction is to report "λ alone insufficient for this architecture/head, post-formula-fix" rather than open a new unplanned round.

## λ=0.10 retune — Step 0 gate result: FAIL, λ-retune line of attack exhausted (2026-09-16)

`config_lam010_retune_b.yaml`/`config_lam010_retune_a.yaml` trained on the lab GPU machine (80 epochs each). Runs: `phic_psi_lam010_retune_b/20260915_181803`, `phic_psi_lam010_retune_a/20260916_020049`. Reran [`diagnostic_logvar_gate.py`](diagnostic_logvar_gate.py) with a `"λ=0.10 (retune)"` entry appended to `ROUNDS` (per its own module docstring: "just appending one more entry"). Full output: [`diagnostic_output/diagnostic_logvar_gate_20260916_085902.{log,md}`](diagnostic_output/), plots updated in place.

**Mechanical verdict: 3 of 4 readings still FAIL — one, for the first time, PASSES:**

| Run | Head | frac unhealthy (last 40 ep) | trend/ep | final std_ratio | Gate |
|---|---|---|---|---|---|
| lam010_retune_b | coa_phase | **0.000** | +0.00011 | 0.930 | **PASS** |
| lam010_retune_b | polarization_angle | 0.950 | +0.00326 | 0.421 | FAIL |
| lam010_retune_a | coa_phase | 0.425 | −0.00453 | 0.546 | FAIL |
| lam010_retune_a | polarization_angle | 0.650 | +0.00220 | 0.559 | FAIL |

**Per `preregistration_lam_retune.md`'s own Scope section ("All four must pass... a single failing head/run keeps the whole round UNINTERPRETABLE — the combo depends on both source vectors jointly"): mechanically still UNINTERPRETABLE**, not a partial pass. Full trajectory checked for both new runs (not just the last-40-epoch gate window, per this repo's full-trajectory rule) — `val_circular_loss_combo_A`/`combo_B` in `lam010_retune_b` stay flat at 0.9833–1.0133 across all 80 epochs (last-10-mean 0.9963/1.0000), no hidden mid-training excursion; same flat-null pattern as every round so far.

**This is the last λ value `preregistration_lam_retune.md`'s fallback order commits to.** Per that document's own Step 0 section ("Gate fails at λ=0.10 too → report as 'λ alone insufficient for this architecture/head, post-formula-fix'... not counted toward a null tally or as counter-evidence"), the correct call here is exactly that: **λ alone (0.01 → 0.05 → 0.10) is insufficient to stabilize `|v|`-space for TCN's coa_phase/polarization_angle heads on this formula, in both poc and baseline mode.** This is a negative result about the retune mechanism, not about the corrected-formula degeneracy hypothesis itself — the central question stays formally unanswered under this line of attack, exactly as the preregistration anticipated it might.

**Correction to `diagnostic_logvar_gate.py`'s own generic FAIL message:** the script prints "Next step: next fallback lambda (0.10)" on any FAIL verdict — that text doesn't know when the round under test *is* the last committed fallback, and reading it literally here would incorrectly suggest a λ=0.15 (or similar) round should be tried next. Per the preregistration's own decision table, it should not be — trying further ad hoc λ values without a new pre-registration would be exactly the after-the-fact threshold-picking this repo's discipline exists to prevent. Flagging this here (frozen, dated) rather than editing the script's hardcoded string, same convention as the earlier `weight_combo_A/B` correction.

**One specific result worth flagging per-case, not averaged away:** `lam010_retune_b`'s coa_phase is the first reading across all three λ rounds (0.01/0.05/0.10) to clear the gate outright (frac_unhealthy=0.000, well inside the trend threshold). `polarization_angle` in the same run moved the opposite direction over training (first-10-epoch mean 0.885 → last-10-epoch mean 0.426, i.e. it got *worse*, not better, under λ=0.10). Both facts are reported as-is: one head in one run is healthy at λ=0.10; the other three readings are not; the pre-registered rule treats this as a single FAIL, and that reporting choice is followed here rather than reopened.

### ⚠ Correction (2026-09-16, same day) — the coa_phase "recovery" above does not hold up against the scatter plots; std_ratio alone is not a substitute for eyeballing predicted-vs-true

The claim in an earlier draft of this entry — that `lam010_retune_b`'s coa_phase clearing the gate was "a real recovery, not an artifact of the window" — does not survive a look at the training-time scatter plots already written to `runs/phic_psi_lam010_retune_b/20260915_181803/scatter/epoch_{0005,0080}.png` (per `_build_callbacks`' scatter-subset hook, no extra GPU work needed to view these). This is exactly the failure mode this repo's diagnostics are supposed to catch, caught one level too late — a good aggregate statistic (std_ratio≈0.93, "healthy") was taken at face value without checking the actual predicted-vs-true shape underneath it.

**What the scatter shows, at both epoch 5 and epoch 80 (same qualitative shape throughout — not something that emerged late):** `φc`'s "predicted (unwrapped) vs. true" panel is not a diagonal cloud — it is **two flat, horizontal bands** (≈−1.2 and ≈+5.2 rad, which are the same angle mod 2π), each covering roughly half the true-value range, with **no slope within either band**. The model is not predicting a per-sample phase at all; it is emitting a value close to one constant direction, and the branch-unwrapping logic (per `formulae_reference.md` A.8) is splitting that single constant into two apparent "bands" depending on which side of the true value it falls on. `val_std_ratio_coa_phase`'s climb from 0.62 (epoch 0) through a spike to 1.66 (epoch 10) down to 0.25 (epoch 20) and settling ≈0.90–0.93 from epoch 40 on is consistent with a **fixed, collapsed output whose population spread happens to converge near the true population's spread** — not with the model learning to track individual samples. This is a std_ratio false PASS: the gate's healthy-band criterion was calibrated to catch collapsed/underdispersed outputs, and it did not catch this one, because a bimodal-constant output can have "healthy" aggregate variance while carrying zero per-sample information.

**The reverse asymmetry also shows up, worth recording precisely because it cuts the other way:** `polarization_angle` (`ψ`) in the *same* run — which FAILS the gate (final std_ratio=0.421) — shows two-branch scatter clusters that each have a real positive slope tracking true `ψ` (visible at both epoch 5 and epoch 80, `.../scatter/epoch_0080.png`'s ψ panel), consistent with the pre-existing, already-documented 2-fold branch ambiguity in ψ reconstruction (`formulae_reference.md` A.8: "ψ is 2-fold ambiguous") rather than pure non-learning. `lam010_retune_a`'s (baseline-mode control) ψ panel shows the same two-branch-with-slope structure. This doesn't flip the mechanical Step 0 verdict — std_ratio<0.5 is still a FAIL by the pre-registered threshold, and that threshold is not renegotiated after seeing this — but it means "FAIL" here is not straightforwardly "no learning" either; the true picture is more mixed than either the PASS or the FAIL label alone conveys.

**This does not change the round's verdict.** The pre-registered rule (`preregistration_lam_retune.md`) is binary and mechanical by design specifically so a result like this — one metric looking better than it is, another looking worse than it is — doesn't get relitigated per-case after the fact. λ=0.10 still fails 3 of 4 readings by the letter of the criterion, and "λ alone insufficient, post-formula-fix" stands as the verdict of record. What this correction changes is confidence in what "healthy std_ratio" *means* on its own: it does not, by itself, certify that a head is producing a real per-sample regression — only a scatter plot does that. Recommending (not yet actioned) that any future Step 0-style gate add a mandatory scatter-plot check alongside the std_ratio number, rather than treating std_ratio as sufficient on its own — flagged in `experiment_index.md`'s "What's still open?" for follow-up.

## Redo-completeness audit and Section E/adversarial-review checks prepped (2026-09-16)

Explicit instruction: redoing the investigation under the corrected formula means redoing *every* check the original performed to reach its conclusions, including ones whose result isn't expected to change — a null result the redo hasn't independently re-earned isn't justified just because the original earned an equivalent-looking one under the wrong formula. Audited every `.py` file in `experiments/phic_psi_poc/` against this directory (full list and disposition in `experiment_index.md`'s "What's still open?").

**Ported, repointed at this redo's own certified 4-model set, and CPU-wiring-verified (config resolution, `best.weights.h5`/`transforms.json` presence, pure-math sanity — no GPU, no real predict call):**
- [`inclination_stratification.py`](inclination_stratification.py) — original's 2026-07-23 adversarial-review follow-up (Table 6.6/§6.7), face-on/mixed/edge-on `ang_MAE` bands for `coa_phase`/`polarization_angle`/`inclination`.
- [`inclination_control_stratification.py`](inclination_control_stratification.py) — companion control, same bands applied to `mchirp` to rule out the banding scheme itself injecting variance.
- [`snr_stratification.py`](snr_stratification.py) — original's Section E, same idea with SNR terciles instead of inclination bands.

None have been run — all three load real checkpoint weights and call `trainer.predict`, the same GPU/eval category as `evaluate_poc.py`, and this machine is CPU-only per `CLAUDE.md`. Queued for the lab GPU machine (`run_commands.md` Stage 2b — renumbered 2026-09-16 from an earlier "Stage 6" once it became clear this batch depends only on Stage 2, not on the λ-retune stages 3–5; see that file's dependency graph).

**Not yet ported — genuine gaps, not oversights, flagged for a priority call rather than silently skipped:** `bootstrap_ang_mae.py` (individual-head shuffle-null CI, ungated — distinct from the preregistration's combo-specific Steps 1–3, which never ran).

## Second batch ported (2026-09-16, same day): `perturbation_trace_standalone.py`, `analyse_predictions.py`, `diagnostic_checks.py`, `plot_certified_memorization.py` — and a real finding from the last one

**`perturbation_trace_standalone.py`** and **`analyse_predictions.py`**: ported, repointed, CPU-wiring-verified (no GPU/predict call run). Both directly relevant to this session's mode-collapse finding — `analyse_predictions.py`'s Table 4 "COLLAPSE" grade (circ_r > 0.9 and angular_mae > 0.5) is exactly the systematic version of the scatter-plot check that caught `lam010_retune_b`/coa_phase's std_ratio false-positive by hand. Also added `.pdf` saving alongside `.png` in `analyse_predictions.py`'s three plotting functions (the original only wrote `.png`) — bringing it in line with this repo's current figure convention, not a change to its logic.

**`diagnostic_checks.py`**: ported with two load-bearing corrections, not a plain copy. (1) Check 6 (gradient chain) originally replicated the combo construction as `complex_mul(z_phic_norm, z_psi_norm)` — the **wrong, pre-correction formula**, no doubling. Fixed to insert `tf_double_angle(z_phic_norm)` before combining, matching `trainer.py`'s actual `_build_combo_vectors`; verified the fix with a synthetic-tensor check (gradient flows through the new stage, `double_angle` genuinely doubles the angle: 0.3→0.6 rad). Porting this unfixed would have silently traced the wrong formula's gradient chain from inside the redo directory. (2) Checks 5/7 (tanh saturation, early-training saturation timing) are **not run** — not a redo of a check expected to reproduce, but structurally inapplicable: this redo uses `activation="linear"` for PERIODIC heads from day 1 (tanh saturation was the original's own Run 3 root cause, already fixed), so a "|value| > 0.99" saturation heuristic on an unbounded linear output would manufacture a false signal, not skip a redundant one. Function bodies kept for reference, not called from `main()`. Check 3's `runs` dict repointed at the redo's actual 7 Round-1 run directories (`phic_psi_poc_redo_{a,b}`, `phic_psi_redo_{tcn,cnn_baseline,cnn_attention,inception_time,resnet1d}`) — verified all 7 resolve to real `history.csv` files.

**`plot_certified_memorization.py`**: this one needed an actual definitional adaptation, not just a repoint. The original singled out exactly 2 models (poc_b, cnn_attention) because those were the two its null was *certified* on. This redo has certified nothing — Step 0 never cleared at any λ — so there's no principled "certified subset" to single out. Adapted to apply the same train-vs-val circular-loss check uniformly to all 4 down-select-confirmed models (poc_a, poc_b, tcn, cnn_attention) instead. This one is CPU-only (reads `history.csv`, no model loading) — **actually run**, not just wiring-verified. Output: [`diagnostic_output/redo_models_train_val_loss.{png,pdf}`](diagnostic_output/).

**Finding, previously hidden by the Round-1 summary table (which only ever reported *validation* circular loss — `NOTES.md`'s own Round-1 table header says "(val, last-10 mean)"): `cnn_attention` shows a large train/validation divergence on `coa_phase`/`polarization_angle` that `poc_a`/`poc_b`/`tcn` do not.**

| Model | Head | train last-10 mean | val last-10 mean | train–val gap |
|---|---|---|---|---|
| poc_a | coa_phase | 0.9680 | 1.0155 | +0.0475 |
| poc_a | polarization_angle | 0.9928 | 1.0009 | +0.0080 |
| poc_b | combo_A | 0.9845 | 0.9999 | +0.0153 |
| poc_b | combo_B | 0.9869 | 0.9895 | +0.0026 |
| tcn | coa_phase | 0.9787 | 1.0093 | +0.0306 |
| tcn | polarization_angle | 0.9800 | 1.0069 | +0.0269 |
| **cnn_attention** | **coa_phase** | **0.5631** | **1.0012** | **+0.4381** |
| **cnn_attention** | **polarization_angle** | **0.5367** | **1.0088** | **+0.4721** |

`cnn_attention`'s training-split circular loss drops to ~0.54–0.56 by epoch 80 (well below the 1.0 null) while its validation loss stays flat at ~1.0 throughout — a textbook memorization signature: the network found a way to reduce loss on the specific training samples' `coa_phase`/`ψ` values without learning anything that generalizes to held-out data. The other three down-selected models show train/val gaps an order of magnitude smaller (0.003–0.05), consistent with genuinely flat behavior on both splits, not memorization.

**This does not overturn any verdict already on record** — the Step 0 std_ratio gate that drives this redo's central decision table is about `poc_redo_b`'s `combo_A`/`combo_B`, not `cnn_attention`'s baseline-mode circular loss, and `cnn_attention`'s positive controls (mchirp/merger_time/snr) were and remain healthy, so its place in the down-select-confirmed 4-model set stands. **What it does change: `cnn_attention`'s validation-flat circular loss on `coa_phase`/`polarization_angle` should not be read as "the network never engaged with these targets" the way `poc_a`/`poc_b`/`tcn`'s flat-on-both-splits behavior can be — it engaged, memorized, and still failed to generalize.** Any future work that uses `cnn_attention` as a comparison point for these two heads specifically should carry this caveat. Exactly the kind of thing "redo every check, even the ones expected to reproduce" was for — this was not visible in any previously-reported number, because no previously-reported number was ever train-vs-val for these two heads on this model.

## Stage 2b (i) GPU results are in — mode collapse confirmed by 4 independent methods, not "uninterpretable" (2026-09-18)

All six Stage 2b(i) scripts plus `perturbation_trace_standalone.py early` ran on the lab GPU machine against the Round-1 (λ=0.01) checkpoints of the certified 4-model set. Full outputs: `inclination_output/`, `snr_output/`, `analysis_output/`, `diagnostic_output/diagnostic_checks_20260916_113913.log`, `bootstrap_output/`, `perturbation_trace_output/`.

### Gate check first, per this batch's own ordering rules

**`diagnostic_checks.py` Check 1 (true label distribution) passes cleanly** — `circular_r` = 0.0035–0.0128 for all three periodic heads, both splits (theory: >0.5 would mean collapsed), max-bin-fraction ≈0.05–0.06 against a uniform expectation of 0.05. No data-pipeline bug. Safe to trust everything else in this batch.

**`perturbation_trace_standalone.py early`'s calibration FAILED.** `mchirp` — the positive control — reads AMBIGUOUS for all 4 models, including under the favorable fresh-init + warmup conditions specifically designed to make it read DIRECTIONAL. Per the script's own pre-declared rule ("if mchirp stays AMBIGUOUS even here, the trace methodology itself is unsound and no verdict from it should be used"): **`final` should not be run under the current instrument as configured** — see recommendation at the end of this entry. Worth recording precisely rather than just "failed": the *paired* statistic (Δ ± SE, t) for mchirp is often strongly significant (tcn t=−4.92, cnn_attention t=−8.73 — a real, large improvement over 25 steps), it's specifically the binary classifier (`mean_cos_sim > 0.2` **and** `net/sum > 0.4`) that never fires. The instrument's continuous signal looks informative; its binary threshold does not — a calibration problem in the classifier's cutoffs for this batch/probe/seed configuration, not necessarily evidence mchirp itself isn't learning early on (it manifestly is, per the paired stats).

### Central finding: mode collapse, confirmed by 4 independent methods, not just "flat loss"

`analyse_predictions.py`'s systematic health-check grade (COLLAPSE = `circular_r > 0.9` **and** `angular_mae > 0.5`, i.e. a near-constant output that's also wrong) finds:

| Model | coa_phase | polarization_angle | inclination |
|---|---|---|---|
| poc_a (baseline) | XX (dead, r=0.54) | **COLLAPSE** (r=0.972) | XX (r=0.59) |
| poc_b (PoC) | **COLLAPSE** (r=0.975) | **COLLAPSE** (r=0.9999) | XX (r=0.56) |
| tcn | XX (r=0.84) | ~ marginal (r=0.64) | XX (r=0.43) |
| cnn_attention | XX (r=0.39) | ~ marginal (r=0.40) | XX (r=0.35) |

Histograms confirm this visually, not just via the summary statistic (`analysis_output/histogram_{coa_phase,polarization_angle}_20260916_113847.png`): `poc_a`/`poc_b`'s predicted `polarization_angle` is a single near-delta-function spike (poc_b: 99.9% of 5,000 validation predictions land in one 10°-wide histogram bin) against a flat/uniform true distribution. `poc_b`'s `coa_phase` shows the same pattern, less extreme (44% in one bin). `poc_a`'s `coa_phase` and `tcn`'s both heads show a milder, still-clearly-wrong concentrated/bimodal shape (not literally single-spike, but nowhere near tracking the flat true distribution). `cnn_attention`'s heads are the closest to spread-out, but still don't track true values (r=0.35–0.40, no meaningful correlation) — this is the *noisy/uninformative* failure mode, not the *collapsed/constant* one that afflicts poc_a/poc_b specifically.

**`diagnostic_checks.py` Checks 2/4/6 rule out an implementation bug as the cause.** Check 2: loss wiring confirmed correct in both modes — poc_b's individual `coa_phase`/`polarization_angle` losses are correctly absent from `head_loss` (poc mode only trains via `combo_A`/`combo_B`), and cross-checked the baseline-mode models' `head_loss` dict listing `huber_loss` for these heads against `trainer.py`'s actual `_baseline_total_loss` source — that registration is inert/bypassed, isotropic circular loss is what's actually applied; not a bug, just a reporting quirk of how `head_loss` gets built for every head regardless of use. Check 4: gradient signal reaches poc_b's `coa_phase`/`polarization_angle` weights via the combo path — kernel gradient norms 0.83/1.11 (both "ok"), weight deltas after one step are large (rel. change 113–125% of the weight's own norm), predictions visibly perturb (`coa_phase` rel_change=2.1%, `polarization_angle` rel_change=1.5%). Check 6: the full gradient chain from `combo_A_pred`/`combo_B_pred` back through the **corrected** `tf_double_angle` stage to `z_phic_raw`/`z_psi_raw` shows healthy, non-vanishing gradients at every stage (0.35–0.75, all "OK") — confirming the redo's own combo-construction fix (this session's earlier correction to this exact check) is live and working end-to-end on the real trained checkpoint, not just in the synthetic-tensor test that verified it in isolation. Check 6's per-sample snapshot independently reconfirms the collapse directly: three example `combo_A_pred` vectors from very different true angles (−1.45, −2.22, +1.76 rad) come back nearly identical (1.468, 1.496, 1.499 rad) — mode collapse visible in three raw numbers, not just an aggregate statistic.

**Conclusion: gradients flow, weights move substantially every step, the corrected formula is correctly wired end-to-end — and training still converges to a degenerate, near-constant output for `poc_a`/`poc_b`'s most-collapsed heads.** This is a genuine optimization/convergence pathology, not a wiring bug this session (or any prior one) introduced. It also directly explains this session's earlier λ=0.10 scatter-plot finding (`lam010_retune_b`'s coa_phase collapsing to two flat, 2π-offset bands) as the same failure mode, present from the very first λ=0.01 Round-1 checkpoint, not something the retune caused or changed.

### `bootstrap_ang_mae.py`: a formal, ungated statistical null across the whole certified set — with one caveat specific to poc_b

10,000-iteration shuffle-null bootstrap on the real validation predictions, all 4 models, all 3 periodic heads:

| Head | poc_a | poc_b | tcn | cnn_attention |
|---|---|---|---|---|
| coa_phase | p=0.649 (worse) | p=0.649 (worse) | p=0.879 (worse) | p=0.976 (worse) |
| polarization_angle | p=0.793 (worse) | p=0.740 (worse) | p=0.692 (worse) | p=0.091 (not sig.) |
| inclination | **p=0.022** ★ | **p=0.005** ★ | **p=0.006** ★ | **p=0.0003** ★ |

**`coa_phase`/`polarization_angle`: not statistically distinguishable from chance in any of the 4 models** (α=0.05) — most read *worse* than the shuffle-null, consistent with the collapse finding above (a constant/wrong-population-bias output should indeed read at-or-below chance, not indistinguishably-at-chance). This is the clean, formal, ungated version of "the loss looks flat" — a real significance test, independent of whether the preregistration's Step 0 std_ratio gate ever cleared (it didn't, at any λ), and it agrees with every other method in this batch.

**Caveat specific to `poc_b`:** `preregistration_lam_retune.md`'s own Step 1 section already flagged that `poc_b`'s individual `coa_phase`/`polarization_angle` predictions aren't raw model outputs — they're reconstructed from `combo_A`/`combo_B` via the branch-disambiguation machinery (`formulae_reference.md` A.8), which **uses ground truth to pick the closest-matching branch among 8 candidates**, and that document explicitly says not to build a significance test on this reconstruction for exactly that reason. `bootstrap_ang_mae.py` does test it anyway (ported directly from the original, which had the same property against its own then-wrong formula). This matters for interpretation, but it cuts in the safe direction here: ground-truth-assisted branch selection can only make a reconstructed prediction look *more* accurate than a genuinely blind one, not less — so if anything this test is biased toward finding false-positive significance for `poc_b`, and it still came back non-significant. The null holds up despite, not because of, the caveat. **`poc_a`/`tcn`/`cnn_attention`'s null readings have no such caveat** — those are baseline-mode models with direct individual-head supervision, no reconstruction involved.
  **[Superseded 2026-12-23 14:01 +05:00: this caveat is wrong; `bootstrap_ang_mae.py` reads the raw heads without the truth, and the real limitation runs the other way. See the entry of that date below.]**

**`inclination` is significant, positively, for all 4 models — an unflagged assumption in this investigation's own methodology needs a caveat now.** `inclination_stratification.py` (this redo's, and the original's) explicitly frames inclination as "the known-uninformative inclination head," used as a same-model noise floor for judging whether `coa_phase`/`polarization_angle`'s band-to-band deviations are real. That framing is not quite right: inclination carries a small but statistically real signal from strain in every model tested here, most strongly for `cnn_attention` (p=0.0003, z=+3.58σ). **Effect size, however, is small — observed ang_MAE is only ~0.02–0.04 rad better than the null mean, well below this investigation's own pre-established 0.10 rad materiality floor** (`preregistration_lam_retune.md`'s Step 2, reused here as the relevant yardstick even though this isn't a preregistered test). Read together: inclination is a small, real, population-level bias, not literally pure noise, but also not a practically meaningful recovered signal — "small-but-real, sub-floor" is the accurate description, not "uninformative." This doesn't overturn anything already concluded (the `coa_phase`/`polarization_angle` null stands either way), but any future argument that leans on inclination as a strict noise floor should carry this caveat.

**Verified against the scatter, not just the p-value (2026-09-18, same day).** The Round-1 training-time scatter plots (`runs/phic_psi_{poc_redo_a,poc_redo_b,redo_tcn,redo_cnn_attention}/<ts>/scatter/epoch_0080.png`) show a genuine, if noisy, diagonal trend in the `ι` panel for **all four models** — visibly different from `φc`/`ψ`'s flat horizontal bands in the exact same images. `cnn_attention`'s `ι` scatter is visually the tightest of the four, matching it having the strongest bootstrap significance (p=0.0003); the visual ranking across all four models tracks the z-score ranking. This rules out the possibility that the bootstrap result is a large-N statistical artifact (n=5000 making a spurious tiny bias register as "significant") with no real per-sample structure behind it — there is real per-sample structure, it's just weak. Confirms rather than revises the "small-but-real, sub-floor" read above.

### Two further findings from a second-opinion review (2026-09-18), one refining the collapse read, one a genuinely new methodology gap

An external review of this session's scatter-vs-p-value discipline raised several points; most were already handled by this investigation's existing wrap-aware `angular_mae`/period conventions (`polarization_angle`'s `period=π` vs. `coa_phase`/`inclination`'s `period=2π` — verified directly against `heads_spec.py`, already correct throughout every ported script) or amounted to renaming statistics already reported (`circular_r` *is* the mean resultant length R already headlined in `analyse_predictions.py`). One claim ("the vMF head calibration issue you've already flagged as deferred") does not correspond to anything in either investigation's documented record — grepped both `experiments/phic_psi_poc/` and this directory for any prior mention, zero hits; treated as ungrounded, not acted on. Two points held up and are recorded here.

**(a) "COLLAPSE" was conflating two different failure modes — genuinely collapsed vs. genuinely bimodal.** `analyse_predictions.py`'s 3-way grade (`ok`/`~`/`XX`/`COLLAPSE`) doesn't distinguish a single-mode constant output from a real two-branch degenerate one, and the `periodic_heads.csv` peak data it already computed (but this investigation hadn't foregrounded) shows both patterns are present: `poc_b`'s `polarization_angle` has **one** peak carrying 99.9% of all 5,000 predictions — a true single-mode collapse, no information. `tcn`'s `polarization_angle` has **two** close-magnitude peaks (78°: 13.6%, 147°: 12.9%) — genuinely bimodal, consistent with the pre-existing, already-documented 2-fold `ψ` branch ambiguity (`formulae_reference.md` A.8), not a collapse to a single constant. `tcn`'s `coa_phase` shows the same two-peak pattern (65°: 12.1%, 335°: 8.1%). This doesn't change any verdict — both patterns still fail to track true values, and the formal bootstrap null covers both — but it sharpens what "fails" means per model: `poc_a`/`poc_b` are non-informative because they collapsed to (near-)one value; `tcn` is non-informative despite showing real bimodal structure, because that structure reflects a known ambiguity rather than per-sample recovery.

**(b) `inclination`'s encoding permits physically-invalid outputs, and roughly half the certified models actually produce them.** Checked `heads_spec.py` directly: `inclination` is declared `TransformKind.PERIODIC, period=2π` — the same full-circle sin/cos-then-`atan2` encoding as `coa_phase` — even though true `ι` is physically restricted to `[0, π]` (`sin(ι) ≥ 0` always; true labels never populate the lower half of the circle). The raw network output has no such constraint (`activation="linear"`, unclamped). Checked whether this matters empirically: `poc_a`'s and `tcn`'s predicted circular *mean* direction for `inclination` has `sin(mean) = −0.84` and `−0.93` respectively — both land in the physically-impossible half of the circle; `poc_b` (`sin=+0.19`) and `cnn_attention` (`sin=+0.82`) land in the valid half. This is a genuine, previously-unflagged model-behavior finding, not a statistical bug: the empirical bootstrap null (computed by shuffling the actual predicted values, whatever range they occupy) stays valid regardless of which half predictions land in, so it doesn't revise the "small-but-real, sub-floor" `inclination` verdict above. It is, however, a plausible partial explanation for why `inclination` recovery is as weak as it is (r≈0.35–0.60) — the network can waste output range on angles no true label ever takes, and two of four models' own mean prediction does exactly that. Worth a design note for any future campaign: bound `ι` to `[0,π]` directly (e.g. a scaled/shifted sigmoid) rather than an unconstrained full-circle encoding. Not actioned this session — no retraining implied or requested.

**Recommended, not yet run: a circular-residual rose plot per head/model**, complementary to the `predicted (unwrapped)` vs. `true` scatter already in use. A `true` vs. wrap-aware-`resid` plot (or its polar-histogram/rose-plot form) would show a collapsed constant predictor as a flat ring (since `const − true` inherits true's own ~uniform spread) and a real recovery as a spike near zero residual — same conclusion as the scatter+bootstrap combination already used, just a cleaner visual for periodic targets specifically, where a linear `pred` vs. `true` scatter can look "boxed" even when the underlying test (bootstrap) already answers whether that's coincidental range overlap or real structure. `rose_plot_residuals.py`, prepped 2026-09-18, CPU-wiring-verified only — needs raw per-sample predictions (GPU/eval work), queued for the lab GPU machine same as the rest of this session's scripts.

**`rose_plot_residuals.py` and `sky_position_mollweide.py` run on the lab GPU machine (2026-09-18) — outputs: [`rose_plot_output/rose_residuals.{png,pdf}`](rose_plot_output/), [`sky_mollweide_output/sky_mollweide.{png,pdf}`](sky_mollweide_output/).**

Rose plot: confirms the existing read without changing it. `coa_phase` residuals spread broadly across the full circle for all 4 models, no spike near zero — no recovery, matching the bootstrap null. `polarization_angle` residuals only populate the right half of the circle (≈−90° to +90°) for all 4 models — this is a **plotting-domain artifact**, not a finding: `ψ`'s period is π, so its wrap-aware residual only ever ranges over `(−π/2, π/2]`, and the bare-minimum script didn't rescale the polar axis for that head specifically (worth fixing if this plot is reused). Within that available half, mass is still spread evenly, not spiked at zero — same "no recovery" conclusion as `coa_phase`, just on a half-domain axis. `inclination` residuals are also broadly spread with no visible spike for any model — **expected, not contradictory**: the real effect there is small (~0.02–0.04 rad against roughly a full radian of spread), too subtle to show as an eyeball-obvious histogram spike at this bin resolution; that's exactly why the formal bootstrap test was needed to detect it in the first place.

Mollweide plot: **inconclusive as rendered**, for a legibility reason rather than a substantive one. 500 overlapping, individually-colored true→predicted line segments per model is too dense to distinguish "uniformly ~85° separation everywhere" from "bimodal — some very accurate, some near-antipodal," which was the specific question this plot was meant to answer (prompted by the second-opinion review's point about 2-detector sky localization forming a near-degenerate ring). All four models look similarly cluttered, no visible relative difference in clustering tightness. **Open follow-up, not done:** a histogram/CDF of per-sample angular separation (rather than a line-per-sample plot) would answer the uniform-vs-bimodal question directly; the raw per-sample separations aren't saved anywhere (only the aggregate mean in `metrics_validation.csv`), so this would need another small GPU/eval pass, not a replot of existing data.

**`sky_angular_separation_hist.py` run on the lab GPU machine (2026-09-18) — settles the question cleanly. Output: [`sky_mollweide_output/sky_angular_separation.{png,pdf}`](sky_mollweide_output/).** All four models show a single, smooth, broad histogram hump (peaked ≈70–90°, symmetric, tapering to zero at both 0° and 180°) and a smooth S-shaped CDF crossing 0.5 near 90° — **no bimodal structure, no separate cluster of well-localized events.** This shape matches almost exactly the textbook null for a uniformly random direction on the sphere relative to the true point (the `sin(θ)`-weighted separation distribution for a truly uninformative predictor). The second-opinion review's alternative hypothesis ("some very accurate, some near-antipodal, averaging to ~90°") does not hold — sky localization reads as genuinely, uniformly uninformative across all four models, consistent with this dataset's 2-detector (H1/L1) setup making sky localization close to a degenerate ring (a plausible, physically mundane explanation, not itself independently confirmed this session). No model stands out as meaningfully different from the others. **Caveat:** this is descriptive only — `sky_position` was never run through `bootstrap_ang_mae.py`, unlike the three periodic heads, so a small sub-floor bias analogous to `inclination`'s cannot be ruled out from the histogram shape alone; the gross "not bimodal" conclusion is solid, a possible faint residual signal is a separate, unasked question.

**Closing that caveat: `bootstrap_sky_separation.py` written 2026-09-18**, the formal significance test for `sky_position` — same shuffle-null procedure as `bootstrap_ang_mae.py`, adapted for great-circle separation instead of 1D wrap-aware ang_MAE. CPU-wiring-verified (perfect-fit synthetic case reads z≈30σ significant; independent-random synthetic case reads p=0.61 not significant; null mean ≈90° matches the theoretical value for two independent uniform points on a sphere).

### `bootstrap_sky_separation.py` result (2026-09-18): significant for all 4 models — and one of them clears this investigation's own materiality floor for the first time

| Model | Observed sep. | Null mean | Δ from null | z | p | Clears 0.10 rad (5.73°) floor? |
|---|---|---|---|---|---|---|
| poc_a | 86.69° | 90.12° | 3.43° | +6.54σ | <0.0001 | no — sub-floor |
| poc_b | 87.02° | 90.05° | 3.03° | +5.51σ | <0.0001 | no — sub-floor |
| tcn | 87.11° | 89.97° | 2.86° | +5.21σ | <0.0001 | no — sub-floor |
| **cnn_attention** | **77.52°** | **90.10°** | **12.58°** | **+23.23σ** | **<0.0001** | **YES** |

All four models read as statistically significant, better-than-random sky localization — refining, not contradicting, `sky_angular_separation_hist.py`'s earlier read. That histogram's gross shape correctly ruled out bimodal structure (still true), but wasn't sensitive enough to detect a real, modest deviation from pure uniformity by eye — the same lesson `inclination`'s bootstrap-vs-histogram comparison already taught earlier this session. `poc_a`/`poc_b`/`tcn` land in that same "small but real, sub-floor" category as `inclination` (Δ≈2.9–3.4°, well under the 5.73° floor this investigation reuses from `preregistration_lam_retune.md`'s Step 2).

**`cnn_attention` is different in kind, not just degree: Δ=12.58° clears the materiality floor outright — the first head/model combination in this entire investigation (original *and* redo) to be both statistically significant and floor-clearing.** This is genuinely new and worth taking seriously, but **not yet confirmed as real per-sample recovery** — exactly the distinction `preregistration_lam_retune.md`'s own Step 3 exists to make for the combo heads (a real per-sample mapping should improve with SNR; a population-level bias, e.g. predicting near a systematic centroid location, improves the mean uniformly regardless of signal strength and doesn't require tracking individual events). `sky_position` was never run through an SNR-stratification-style check — `snr_stratification.py` only covers `coa_phase`/`polarization_angle`/`inclination` — so this distinction is **unresolved for this finding**, not established either way.

**A live, specific alternative hypothesis, not idle caution:** `cnn_attention` is the same model `plot_certified_memorization.py` already caught memorizing training-set `coa_phase`/`polarization_angle` values without generalizing (train loss → 0.55, val loss flat at ~1.0, this session's earlier finding). A population-level-bias-via-memorization explanation for this sky-position result is a natural extension of an already-confirmed pattern in this exact model, not a generic "maybe it's a bug" hedge — though unconfirmed, since no train-vs-val loss comparison exists for `sky_position` the way it does for the periodic heads.

**Does not change the redo's central verdict** — `sky_position` is a peripheral head, not part of the φc/ψ degeneracy question the redo exists to answer, and the `coa_phase`/`polarization_angle` null across all 4 models stands regardless. But it is the single most interesting open thread this redo has produced, and it's specifically flagged here rather than folded quietly into a closing summary: **`cnn_attention`'s sky-localization result needs an SNR-stratification check (or an equivalent per-sample-recovery test) before it can be called real skill instead of a memorization-driven population bias.**

**Follow-up check (2026-09-18, same day): the simplest population-bias explanation is now ruled out, not just suspected.** Computed directly from the true validation labels (5,000 samples, CPU-only, no model): `sin(dec)` has mean=0.0069, std=0.574 (uniform-on-sphere theory: mean=0, std=0.577) — the true sky-position population is genuinely uniform, no detectable clustering. A hypothetical model that always predicts the single population-mean direction, ignoring the input entirely, scores **89.41° mean separation — statistically indistinguishable from the 90° null**, nowhere near `cnn_attention`'s 77.52°. So the laziest possible shortcut (ignore the input, guess the population average) cannot explain this result; whatever `cnn_attention` is doing uses something sample-specific, not a population skew.

This leaves two live, non-exclusive explanations rather than one dismissible one: **(a)** genuine, if partial, localization via cross-detector amplitude ratio — this dataset has only 2 detectors (H1/L1), so full timing-triangulation is essentially unavailable (consistent with everyone's ~90° null baseline), but sky position also drives each detector's antenna-pattern response (`curriculum.py`/`formulae_reference.md` A.5 already model `F_plus`/`F_cross` as explicit functions of sky position for this exact reason), so the *relative* H1/L1 amplitude carries some real, coarse directional information independent of timing — plausible that an attention architecture extracts this better than a TCN; **(b)** a subtler shortcut than pure population-mean collapse, consistent with this model's already-documented memorization tendency, not ruled out by the centroid test above. **SNR-stratification remains the decisive discriminator**, same logic used throughout this investigation: real physical recovery (path a) should improve monotonically with SNR; a memorization-style shortcut (path b) has no reason to track signal quality. Not run yet.

### `snr_stratification_sky_position.py` result (2026-09-18): discriminator resolves cleanly in favor of real recovery for `cnn_attention`

| Model | Low SNR | Mid SNR | High SNR | Monotonic? | High-SNR Δ from null | Verdict |
|---|---|---|---|---|---|---|
| poc_a | 86.56° | 86.52° | 86.99° | NO | +3.01° | NULL |
| poc_b | 86.76° | 87.20° | 87.10° | NO | +2.90° | NULL |
| tcn | 86.12° | 87.74° | 87.47° | NO | +2.53° | NULL |
| **cnn_attention** | **80.15°** | **77.95°** | **74.47°** | **YES** | **+15.53°** | **REAL-RECOVERY-CONSISTENT** |

`cnn_attention` passes both conditions of the Step-3-style test: monotonic improvement across all three SNR terciles, and the high-SNR tercile alone clears the 5.73° (0.10 rad) floor by nearly 3× — actually a *larger* effect (+15.53°) than the pooled bootstrap result (+12.58°), since the low/mid terciles pull the average down. `poc_a`/`poc_b`/`tcn` all read cleanly NULL — flat, non-monotonic, sub-floor — no change from the earlier picture.

**This meaningfully weakens the memorization-shortcut hypothesis without claiming certainty about mechanism.** A training-set-memorization artifact has no reason to track per-sample SNR; a genuine strain→direction mapping does, and that's the pattern observed. "REAL-RECOVERY-CONSISTENT" is the honest label this investigation's own decision-table language uses — not "proven" — since the specific physical channel (cross-detector H1/L1 amplitude-ratio information via sky-dependent antenna pattern, the leading hypothesis above) was never directly tested, only found consistent with the SNR-dependence observed here.

**Closes this thread.** Peripheral to the redo's central `coa_phase`/`polarization_angle` question, which stands unaffected — but this is the first result anywhere in this investigation, original or redo, to pass every check this repo's own discipline requires of a positive finding: statistically significant, floor-clearing, and monotonic with SNR. Worth carrying forward as a genuine, if secondary, discovery of this redo rather than filed away as noise.

### Stratification checks (inclination, inclination-control, SNR): consistent with the null, no floor-clearing effect anywhere

`inclination_stratification.py`: face-on→edge-on deltas for `coa_phase`/`polarization_angle` range from −0.046 to +0.012 rad across all 4 models — no model clears anywhere near the 0.10 rad floor, and the "improves face-on→edge-on?" flag is inconsistent across models (some YES, some NO) at magnitudes this small, i.e. noise-level disagreement, not a real trend. `inclination_control_stratification.py` (mchirp banded the same way): MAE spread only 0.05–0.08 across bands, R² spread 0.006–0.017 — banding itself doesn't inject variance at a scale relevant to the above, ruling out "the bands themselves are noisy" as an alternative explanation. `snr_stratification.py`: same story, high-SNR-tercile deltas −0.033 to +0.021 rad, no model both monotonic and floor-clearing. All three checks are consistent with each other and with `bootstrap_ang_mae.py`'s formal null.

### Recommendation on `perturbation_trace_standalone.py final`

Given `early`'s calibration failed on its own pre-declared terms, and given the central question is now answered with high confidence by four *other*, independently converging methods (collapse histograms, gradient-chain health check, formal bootstrap significance, stratification), **running `final` now would add little and its output would be formally untrusted by this batch's own rule anyway.** If the perturbation-trace instrument is still wanted (e.g. to characterize `cnn_attention`'s train/val memorization mechanism specifically, which this batch hasn't directly traced), the classifier's `mean_cos_sim`/`net_vs_sum` thresholds would need recalibrating first — a real piece of follow-up work, not a quick rerun. Left as an open decision for the user, not run unilaterally.

## Paper-review correction pass (2026-09-23) — inclination and the dataset's population prior

A close read of `004_methods.tex` and the thesis chapter's inclination section (§6.7), done as part of a broader notation/consistency pass on the redo's paper (see `../gw_research_paper/000_preamble.tex`'s macro consolidation and `UNDERSTANDING.md`'s Tooling track for that side of the same session), turned up two independent, unrelated errors in how this study's own dataset and one of its control heads were described — plus a third finding that only surfaced once the first two were checked properly.

**1. The face-on/edge-on over-representation direction was backwards.** `004_methods.tex` claimed the flat-in-$\iota$ draw "over-represents edge-on systems... does not bias the null toward a self-serving conclusion." Checking this against the paper's own already-published population-balance numbers (`003_prereq_study.tex:27`: 28.7% face-on at $|\cos\iota|>0.9$, 32.7% edge-on at $|\cos\iota|<0.5$) against what true isotropy gives in the same bins (10%/50%) shows the opposite: this dataset has ~3× the isotropic face-on fraction, well under two-thirds the isotropic edge-on fraction. Since face-on is where the $\varphi_c/\psi$ degeneracy is strongest, over-representing it pads the population with hard-to-recover cases — mildly *favors* a null result, not protects against a self-serving one. Fixed in `004_methods.tex` and (independently, since it restated the same backwards claim rather than being copied) `thesis/chapter_phic_psi_degeneracy.{md,tex}` §8.3. A follow-up pass made explicit that "mildly favors a *pooled* statistic" and "the *band-stratified* check shows the null doesn't depend on it" are answers to two different questions, not a contradiction — the first sentence needed both halves stated together, not just asserted side by side.

**2. The population table's stated $\iota$ support, $[0,\pi]$, was also wrong.** Building the illustrative figure for (1) showed the real `inclination` column (`combined_repackaged.hdf`, `params[:,2]`) spans the full $[0,2\pi)$, not $[0,\pi]$ — traced to the actual generator, `ml-gw-search/mlgwsc-1/gen.py:201` (`angles = np_gen.uniform(0., 2*np.pi, 3)`, drawing `coa_phase`/`inclination`/`polarization_angle` identically), matching `heads_spec.py:99-100`'s `PERIODIC, period=2π` declaration for the inclination head. Fixed the table. Checked whether this affects anything load-bearing: no — every downstream use of $\iota$ (curriculum weight, $k_1$/$k_2$, the combo construction, the prereq sweep) depends on it only through $\cos\iota$, and $\cos(\cdot)$ being $2\pi$-periodic and even means $\mathrm{Uniform}(0,2\pi)$ and $\mathrm{Uniform}(0,\pi)$ give the *identical* $\cos\iota$ distribution — exactly why the 28.7%/32.7% cross-check in (1) matched regardless of which range was assumed.

**3. That raised a real question — does the inclination control head have its own structural degeneracy? — investigated and confirmed, but it turned out not to explain what it was expected to explain.** If the strain only carries information about $\cos\iota$ (standard, universal physics for a non-precessing dominant-$(2,2)$-mode-only signal, exactly this dataset's generation), then the sign of $\sin\iota$ — i.e. whether the true label landed in $(0,\pi)$ or $(\pi,2\pi)$ — should be exactly as unrecoverable from strain as $\varphi_c$/$\psi$ are, since `heads_spec.py`'s `PERIODIC` transform stores the raw, unfolded two-vector with no compensating fold anywhere in `inclination_stratification.py`'s evaluation either. Rather than trust this from memory, checked it directly: `ml-gw-search`'s own `.venv` has `pycbc==2.9.0` installed, so `pycbc.waveform.get_td_waveform(approximant='IMRPhenomD', ...)` was called once at `inclination=1.0` and once at `inclination=2π-1.0`, identical masses/phase/`delta_t`/`f_lower` to `gen.py`'s own call. Result: `max|Δh_plus| ≈ 1.4e-34`, `max|Δh_cross| ≈ 1.9e-34`, against a signal scale of `≈4.2e-19` — floating-point-identical, on the real production generator, not the toy model. The degeneracy is real and exact.

But a Monte Carlo idealization (true $\iota\sim\mathrm{Uniform}(0,2\pi)$, a predictor that recovers $\cos\iota$ perfectly but guesses $\sin\iota$'s sign at random) predicts an angular MAE of $\approx0.785$ rad ($\pi/4$, half the $\pi/2$ null) — a large, easily-visible improvement. The paper's actual reported inclination effect, $\approx0.02$–$0.04$ rad, is 20–40× smaller than that. So the confirmed degeneracy sets a hard ceiling on how well this head could ever score, but it does not explain the specific small number already on record — that story predicts an effect far bigger than what's observed.

**Follow-up (same day): the actual scatter plot resolved it, and it wasn't either hypothesis tested.** `inclination_stratification.py` was extended to save a per-model predicted-vs-true scatter (`inclination_output/inclination_scatter_<ts>.{png,pdf}`), since this repo's own house rule (`008_discussion.tex`: mechanism inspection, not a summary statistic) applies here exactly as it did to `std_ratio`. Run on the lab GPU machine, eyeballed independently by the user and against the data directly here. Result: **no diagonal trend toward either the true value or the confirmed exact mirror value, in any of the four models** — ruling out the Monte Carlo hypothesis above. Instead, predictions cluster into a handful of preferred angles largely independent of the true value, quantified via this head's own `circ_r` (already computed by the script, just not previously surfaced for this head): `poc_a` 0.603, `poc_b` 0.534, `tcn` 0.432, `cnn_attention` 0.317 — well short of this paper's own `circ_r>0.9` COLLAPSE grade (used for $\varphi_c$/$\psi$), but far above the $\approx0$ either clean noise or genuine recovery would give. **Partial mode collapse**, a third distinct failure mode from both of the hypotheses tested. Strikingly, the ranking tracks each model's own $\varphi_c$/$\psi$ collapse severity exactly — the two COLLAPSE-graded models have the highest inclination `circ_r`, the two not-collapsed models the lowest — pointing at a shared training-dynamics cause across a model's periodic heads, not head-specific physics.

**A second, unplanned finding from generating that first-ever scatter artifact: the paper's prior claim about it was unsubstantiated.** `006_results.tex` §6.7 and the mirrored thesis section both stated, before this pass, that the "small, real signal" reading was *"verified against the underlying scatter plots directly... a genuine, if noisy, diagonal trend."* No such artifact existed anywhere in this repo before this session — `inclination_stratification.py` computed and discarded predictions in memory, saving only aggregate tables. So that specific sentence wasn't traceable to any file, and the real, first-ever artifact shows the opposite of what it claimed. Corrected in `006_results.tex` §6.7 (title + body + the parallel bootstrap-section sentence), `thesis/chapter_phic_psi_degeneracy.{md,tex}` (same three spots), and both claim-to-artifact appendices: "small, real, sub-floor signal" → "partial mode collapse, not a small real signal or a clean noise floor," backed by the `circ_r` numbers and the real artifact.

**None of this touches the paper's headline $\varphi_c/\psi$ null**, checked explicitly rather than assumed: that result rests on four methods measured directly on $\varphi_c$/$\psi$'s own predictions (collapse/histogram inspection, the gradient-chain trace, the bootstrap on $\varphi_c$/$\psi$ directly, and the SNR/inclination-band stratification of $\varphi_c$/$\psi$ itself) — none of which consume inclination's own recoverability. Inclination's role was always secondary/interpretive calibration, and `008_discussion.tex`'s threats-to-validity list already hedged this exact point before this investigation started. The pre-registered 0.10 rad materiality floor and the other positive controls (mchirp, merger_time, SNR, sky_position) are untouched.

Full mechanism write-up (the settled, current version, not this investigative trail) lives in `UNDERSTANDING.md` §4.

## Tooling aside (2026-09-23) — two `\ensuremath` bugs found while extending the paper's notation macros

Hand-editing `\combo`/`\comboA`/`\comboB`/`\comboAFull`/`\comboBFull` (`../gw_research_paper/000_preamble.tex:22-26`) to learn `\ensuremath`, as a small side-exercise during the same session as the inclination/population-prior correction pass above, introduced two bugs in the same edit — both instructive enough to write up in full, even though the settled rules they taught are what actually belongs in `UNDERSTANDING.md` (Tooling §T.1.1).

**Bug 1 — a hand-written `$...$` inside an `\ensuremath{...}` argument breaks math-mode tracking.** Broken: `\newcommand{\comboAFull}{\ensuremath{\comboA\ $(2\varphi_c+2\psi)$}}`. `\ensuremath{#1}` checks `\ifmmode`: if not already in math mode, it wraps `#1` in `$...$` itself. If `#1` also contains a hand-written `$`, that `$` doesn't add "more math" — it toggles whatever mode is currently active. Trace: `\ensuremath` opens math with its own `$`; `\comboA` is processed fine (already in math mode, no new `$` needed); the body's own `$` then *closes* that math, since a `$` while already in math mode closes rather than opens; `(2\varphi_c+2\psi)` is then typeset in plain text mode, where `\varphi_c` isn't a valid command; the body's second `$` reopens math; `\ensuremath`'s own closing `$` closes it again. Actual compile result: `! Missing $ inserted.` at every `\comboAFull`/`\comboBFull` call site, cascading errors through the rest of the document (verified — `pdflatex` exits 1). Fixed: `\newcommand{\comboAFull}{\ensuremath{\comboA\ (2\varphi_c+2\psi)}}` — one `\ensuremath`, no nested `$`.

**Bug 2 — a bare multi-letter word inside math mode renders as italicized, implicitly-multiplied single letters, not the word.** Broken: `\newcommand{\combo}[1]{\ensuremath{combo_\text{#1}}}` — `\text{}` wraps `#1` (e.g. "A") but not `combo` itself. A bare `combo` inside math mode is parsed as five separate one-letter variables (c, o, m, b, o), each set in math italic and implicitly multiplied — renders as *c o m b o*, not the upright word "combo." Silent, not a compile error, which is what makes it easy to miss and exactly why it's worth writing down. Fixed: `\newcommand{\combo}[1]{\ensuremath{\text{combo}_\text{#1}}}`.

Also simplified, not a bug: `\comboA` was originally `\ensuremath{\combo{A}}`, double-wrapping since `\combo` already calls `\ensuremath` itself — harmless (the inner call no-ops when already in math mode) but pointless, since `\ensuremath`'s whole purpose is being the one place that decides whether a `$` is needed. Simplified to `\newcommand{\comboA}{\combo{A}}`.

## Next steps

- [x] Step 0 — branches, folder, shared checkpoint-callback fix
- [x] Step 1.1/1.2/1.6 — prerequisite checks, redone under corrected formula
- [x] Step 2.2/2.3 — `transform_utils.py`/`curriculum.py`/`trainer.py` implemented and verified
- [x] Step 3 — `validation_script.py`, 29/29 checks pass
- [x] Config YAMLs for the full 7-architecture Round-1-equivalent sweep — verified end-to-end on CPU before handoff
- [x] Full 7-architecture sweep trained on the lab GPU machine (2026-09-15, see above)
- [x] Down-select re-validation — original 4-model certified set (poc_a, poc_b, tcn, cnn_attention) confirmed still holds, on fresh evidence
- [x] Step 0 std_ratio gate (`diagnostic_logvar_gate.py`) — **FAILS on both heads, both poc_redo_a and poc_redo_b.** Verdict: UNINTERPRETABLE, not NULL. Failure appears in baseline mode too, so it's very unlikely to be formula-specific — most likely λ=0.01 insufficient for TCN here, matching the original's own pre-retune finding.
- [x] λ-retune criterion pre-registered — [`preregistration_lam_retune.md`](preregistration_lam_retune.md), written 2026-09-15 before any retune exists. Primary tests: `poc_redo_b`'s `combo_A`/`combo_B` own angles (not individual φc/ψ — those have no direct supervision in poc mode). `poc_redo_a` retrained in parallel as a required control. Frozen from this point — dated addenda only if it needs revision later.
- [x] λ=0.05 configs built — [`config_lam005_retune_b.yaml`](config_lam005_retune_b.yaml) (primary, copied from `config_poc.yaml`), [`config_lam005_retune_a.yaml`](config_lam005_retune_a.yaml) (required control, copied from `config_baseline.yaml`). Both verified end-to-end on CPU (forward pass, loss, gradient step, no `None` grads).
- [x] λ=0.05 trained on the lab GPU machine and Step 0 gate rerun (2026-09-15) — **FAILS again, all four readings.** Verdict: still UNINTERPRETABLE. See "λ=0.05 retune" section above.
- [x] λ=0.10 fallback configs built — [`config_lam010_retune_b.yaml`](config_lam010_retune_b.yaml), [`config_lam010_retune_a.yaml`](config_lam010_retune_a.yaml), both CPU-verified (forward pass, loss, gradient step, no `None` grads). Last step the preregistration's fallback order commits to.
- [x] λ=0.10 trained on the lab GPU machine and Step 0 gate rerun (2026-09-16) — **FAILS, 3 of 4 readings** (one, `lam010_retune_b`/coa_phase, passes for the first time). Per the preregistration's own decision table: **λ alone insufficient for TCN coa_phase/polarization_angle, post-formula-fix.** λ-retune line of attack exhausted — see "λ=0.10 retune" section above.
- [ ] **Open decision point, not yet made:** the preregistration commits only through λ=0.10 and explicitly does not authorize a new ad hoc λ value after seeing this result. Steps 1–3 (bootstrap significance, effect size, SNR stratification) never ran — Step 0 never cleared at any tried λ. Whether to pursue a different stabilization mechanism (not λ alone), accept this as the redo's terminal state on this architecture, or something else, is a call for the user to make, not a threshold to invent post hoc.
- [x] Redo-completeness audit (2026-09-16) — every original `.py` checked against this directory; disposition in `experiment_index.md`.
- [x] `inclination_stratification.py`, `inclination_control_stratification.py`, `snr_stratification.py` ported, repointed at the redo's certified 4-model set, CPU-wiring-verified. Run on the lab GPU machine on 2026-09-18 (status updated 2026-12-13 23:46 +05:00).
- [x] `perturbation_trace_standalone.py`, `analyse_predictions.py`, `diagnostic_checks.py` ported (with corrections — see the audit entry above), CPU-wiring-verified. Run on the lab GPU machine on 2026-09-18, the perturbation trace for its `early` stage only (status updated 2026-12-13 23:46 +05:00).
- [x] `plot_certified_memorization.py` ported and adapted (uniform 4-model application, not the original's 2-model "certified" framing), **actually run** (CPU-only) — found `cnn_attention`'s train/val memorization divergence on `coa_phase`/`polarization_angle`, see finding above.
- [x] `bootstrap_ang_mae.py` ported 2026-09-16, repointed at the redo's certified 4-model set, CPU-wiring-verified (config resolution + a statistical-logic sanity check: synthetic perfect-fit case reads significant at z≈24σ, synthetic independent-random case correctly reads not significant at p=0.68). **This closes the redo-completeness audit** — every original `.py` check now has a redo counterpart, except the per-λ training-launcher wrappers, which the redo's config-based workflow already covers directly.
- [x] All six Stage 2b(i) GPU scripts, plus `perturbation_trace_standalone.py early`, run on the lab GPU machine (2026-09-18) — see the dated entry above. **`coa_phase`/`polarization_angle` read as a formal statistical null (bootstrap p≥0.65 for every model but one, which is p=0.09/not significant), and `poc_a`/`poc_b`'s collapse is confirmed as a genuine constant-output pathology, not an implementation bug (gradient chain healthy end-to-end).** Stratification checks (inclination, SNR) agree — no model clears the 0.10 rad materiality floor anywhere.
- [ ] `perturbation_trace_standalone.py early`'s mchirp calibration FAILED (AMBIGUOUS for all 4 models) — `final` not run, per the batch's own pre-declared rule. Open decision, not made: recalibrate the classifier's thresholds and retry, or treat the central question as sufficiently answered by the other four converging methods without it.
- [ ] **Open decision point (carried over, still not made):** the λ-retune line of attack is exhausted (preregistration commits through λ=0.10 only). This session's broader Stage 2b(i) evidence (bootstrap null + collapse confirmation + clean gradient chain) now answers the redo's central question with much higher confidence than "UNINTERPRETABLE" for `coa_phase`/`polarization_angle` specifically — worth a fresh read of whether this redo's overall verdict should be updated from "blocked/uninterpretable" to something more decisive, now that ungated evidence has caught up to what the gated λ-retune path couldn't resolve. Not decided here — flagged for the user.

**The redo folder produced its first full-sweep result on 2026-09-15** — infrastructure is fully validated (positive controls healthy across all 7 runs, periodic checkpoints, plot/eval pipeline all confirmed working). The λ-retune line of attack (Stages 3–5) is exhausted and inconclusive on its own terms ("λ alone insufficient," UNINTERPRETABLE per the preregistration's own gated criterion). **But Stage 2b(i)'s broader, ungated batch (2026-09-18) now gives the central question — does the corrected formula let the model learn where the wrong one couldn't — a much clearer answer for `coa_phase`/`polarization_angle` specifically: no, confirmed by a formal bootstrap null across all 4 certified models, a systematic mode-collapse diagnosis for `poc_a`/`poc_b` with gradient-level confirmation it isn't a bug, and three independent stratification checks all agreeing no model clears this investigation's own materiality floor.** This is evidence *about* the corrected-formula degeneracy hypothesis in a way the blocked λ-retune path never reached — not yet formally reconciled with the preregistration's own "UNINTERPRETABLE" language (that gate tested a narrower, different target — combo_A/combo_B directly, not the reconstructed individual angles most of this new evidence uses), but the overall picture is no longer "we don't know," it's "very likely a real null, on strong convergent evidence, with the one weak byproduct being inclination's small sub-floor bias worth a caveat elsewhere."

## Paper and chapter wording sweep; paper moved to the sibling repo (2026-09-30 to 2026-10-19)

- **Architecture-pool claim corrected.**
  The paper and the thesis chapter said "five trunk architectures", but only four models from two distinct trunks (`tcn`, `cnn_attention`) are analysed.
  The narrowing came from the Round-1 down-select (see "Down-select re-validation" above): all 7 configurations sat at the null on `coa_phase`/`polarization_angle`, so selection used positive-control validation R² (mchirp / merger_time / SNR), not the std_ratio gate, and with no numeric threshold.
  Both documents now state the screen, the criterion and its lack of a threshold (paper §4.2/§8.2/threats/appendix row/abstract/intro; chapter §4.2/§8.2/§8.3/appendix row, `.md` and `.tex` mirrored).
- **Still open, decision not made:** the three dropped trunks (`cnn_baseline`, `inception_time`, `resnet1d`) were never run through the ungated battery, and every configuration uses a single seed (42).
  Speculative options, none authorized: an evaluation-only pass over the existing Round-1 checkpoints (pre-registered first; `inception_time` and `cnn_baseline` would be control-failed), and/or seed replication of the two kept trunks.
- **Paper is now canonical in `../gw_research_paper`** (Overleaf-linked; paper commit `c67992b`, 2026-10-19).
  The in-tree `paper/` copy had diverged (the sibling was ahead in `001_introduction.tex`, `main.tex`, `000_preamble.tex`) and was removed; `collect_figures.py` and `figures_registry.yaml` moved to `scripts/` and now copy only into the sibling.
  Docs that cited `paper/000_preamble.tex` (`UNDERSTANDING.md`, `model_labels.py`, the two mentions above in this file) were repointed.
- **New file:** `paper_summary.md`, a prose summary of the paper for external review (prospective supervisor).
- **Inclination wording fixed (2026-10-19).**
  §6.7 (paper and chapter) reframes inclination as partial mode collapse, "not a small real signal", but other passages still described a "small but statistically real sub-floor signal".
  Now aligned to §6.7: paper abstract, conclusion, future work (§8.5) and the sky-position comparative in §6.8; chapter §1 overview, §6.8 comparative, §8.3 threats bullet, §8.5 future work and conclusion (`.md` and `.tex` mirrored).
  The sky-position table verdicts ("small-but-real, sub-floor") are unchanged: they describe the sky effect, which is statistically significant but below the materiality floor.

## Sky-position control numbers corrected (2026-10-19)

- **Bug found.**
  `analyse_predictions.py`'s sky block treated `true`/`pred["sky_position"]` as `(N, 3)` unit vectors and took `arccos` of their dot product.
  After `transforms.inverse`/`physical_targets` they are `(N, 2)` (dec, ra) arrays, so the dot product was meaningless, clipped to 1, and gave a median error of exactly 0.0° for every model.
  The report's "sky position 4.4°-10.3° mean angular error" (`analysis_output/analysis_report_20260916_113847.md`) is therefore wrong.
  The same ported script in `experiments/phic_psi_poc/` carries the same bug (its sky numbers, e.g. 8.2°/8.7°, are affected); not edited, noted here.
- **Correct values** are the great-circle separations in `bootstrap_output/bootstrap_sky_separation_20260918_151359.md`: 86.7° (poc_a), 87.0° (poc_b), 87.1° (tcn), 77.5° (cnn_attention) against a shuffled null of about 90°.
  Sky position is therefore a weak control; only `cnn_attention` clears the materiality floor.
- **Fix.** `analyse_predictions.py` now converts (dec, ra) to unit vectors (`radec_to_unit_vector`) and uses `angular_separation`.
  Not rerun: the 2026-09-16 report is auto-generated and left unedited, and its sky table is superseded by the bootstrap artifact above.
  A rerun is eval-only on the existing Round-1 checkpoints (`runs/phic_psi_poc_redo_a|b`, `phic_psi_redo_tcn`, `phic_psi_redo_cnn_attention`, weights and transforms present); it would regenerate the report and the mchirp scatter under a new timestamp, so every reference to `20260916_113847` would need repointing.
- **Unaffected:** the phi_c/psi null and every other check (bootstrap, SNR and inclination stratification, gradient trace, collapse inspection) use other code paths; mchirp, merger_time and SNR remain healthy positive controls.
- **Edited to match:** paper abstract, introduction, §2 (eight parameters in seven heads), §5, §6.8; thesis chapter (`.md`/`.tex`) overview, §2, §5, §6.8; `paper_summary.md`.
- **Also open:** `analyse_predictions.py` loads 2,000 validation samples (`max_samples=2000`) while the paper's collapse figure says 5,000; not checked.

## analyse_predictions.py rerun on 5,000 samples (2026-10-19)

- **Runs.**
  A first rerun (`20261019_124314`) used the script's old `max_samples=2000`; a second (`20261019_125442`, logs in `analysis_output/`) uses all 5,000 validation samples (`max_samples=5000`), on the same Round-1 checkpoints.
- **Sky fixed.**
  Mean separation 86.69° (poc_a), 87.02° (poc_b), 87.11° (tcn), 77.52° (cnn_attention); medians 86.4°, 87.0°, 86.7°, 77.5°.
  These equal the `bootstrap_sky_separation_20260918_151359.md` values to two decimals.
- **Now consistent with the bootstrap scripts.**
  The 5,000-sample φc and inclination ang_MAE equal the observed values in `bootstrap_ang_mae_20260916_113955.md` (e.g. poc_a φc 1.5736, poc_b φc 1.5716); the 2,000-sample report did not.
  poc_b's ψ top bin is 0.999, so "99.9% of 5,000 validation samples in one 10° bin" is backed by this report.
- **Numbers that moved** (health-check grades unchanged; poc_a ψ, poc_b φc and ψ remain COLLAPSE; every angular error still at the π/2 and π/4 baselines):
  φc circ_r 0.542/0.975/0.840/0.386 -> 0.532/0.971/0.836/0.385 and ang_MAE 1.586/1.535/1.590/1.616 -> 1.574/1.572/1.585/1.594;
  ψ circ_r 0.972/1.000/0.639/0.396 -> 0.966/1.000/0.629/0.395 and ang_MAE 0.801/0.801/0.799/0.785 -> 0.785/0.784/0.788/0.778;
  R² ranges chirp mass 0.920-0.960 -> 0.921-0.961, merger time 0.906-0.928 -> 0.901-0.921, SNR 0.741-0.789 -> 0.749-0.794.
- **Edited to match:** paper Table 1, §5 ranges, mchirp scatter figure (`scatter_mchirp_20261019_125442.png`, copied by `scripts/collect_figures.py`; the old PNG removed from the paper repo), appendix map row; thesis chapter Table 6.1, §5.2 text, Fig. 5.4 caption, appendix rows (`.md`/`.tex`); `scripts/figures_registry.yaml`; `paper_summary.md`.
- **Left as dated history:** `NOTES.md` entries and `closing_summary.md` that cite the 2026-09-16 report.

## Session close: wording sweeps, the q_value split, the carry-over file (2026-10-19 16:38 +05:00)

**What landed** (verified from `git log`):
- Paper, sibling repo `main-minor-3` to `main-minor-6`: the sky-position control claims, the §2 hypothesis and baseline wording, the `w(ι)` scope clause, and the `circ_r`/`std_ratio` fixes.
- Chapter mirrors (minor-20, minor-21), `UNDERSTANDING.md` §2.4–2.9 and the §3.8 correction (minor-20, minor-21, minor-24), and `CLAUDE.md` (derived-from header, timestamps, claim vocabulary; minor-22).
- `q_value`, pushed at `0ace363`: merge of `master` (minor-2), `WORKING_CONVENTIONS.md` (minor-1), the `PeriodicCheckpoint` cherry-pick (minor-3), and the carry-over snapshot, `experiments/q_recovery/` and `gen_py_data_pipeline.md` (minor-4).
- This branch: `qvalue_carryover.md` (minor-23) and the removal of `experiments/q_recovery/` (minor-25).

**Decisions recorded** (the author's, stated this session):
- The sister paper keeps only the recoverable heads; φc and ψ are excluded and the reason cites this experiment; sky position is not a goal and is reported as a secondary result; inclination only as `cos ι`, which is untested.
- A new dataset `combined_repackaged2` will use the same generator and distribution with a recorded seed; the existing dataset is to be released as is on Zenodo (stated plan, not done).
- `q_value` takes route B, cherry-picking instead of merging `master`, to keep about 1.7 GB of `runs/` and the redo folder off that branch.
- The inclusion rule's N, M, K and the per-head floor are open and must be fixed before any training.

**Findings made this session:**
- Verified: `src/gwml` is identical on `q_value` and this branch except `PeriodicCheckpoint` and one note; the corrected φc/ψ math lives only in `experiments/phic_psi_poc-redo/{trainer,transform_utils,curriculum}.py`.
- Verified: `q_value`'s default configs still train `coa_phase`, and its `PLAN.md` and `heads.py` text says tanh while the code is linear.
- Verified: `std_ratio` pools both components, so a head collapsed at encoded angle $\theta_0$ reads $|\sin(\theta_0-\pi/4)|$. Inferred: this explains the 0.930 pass at λ = 0.10 (the collapse angle at λ = 0.10 was not measured).
- Verified: inclination uses Huber because it is the registry default; no inclination-specific rationale was found in the docs searched.
- Verified: the cherry-pick of `09a4980` applies cleanly to `q_value`.

**Open, carried forward:**
- The three Round-1 trunks dropped at the down-select were never run through the full battery, and every configuration used seed 42.
- Inclusion-rule values, the with/without sky-head test, and the `cos ι` test are not run.
- The data-availability text in the paper and chapter needs the Zenodo DOI once it exists.
- The phic PR into `master` is not opened; `experiments/q_recovery/` was removed here so it does not ride along.
- The compiled paper has no abstract (`\input{000_abstract}` is commented out in `main.tex`).

**State at close** (from `git branch -vv`; remotes not re-fetched):
- Main repo: `poc/phic-psi-degeneracy-redo` at `07285de`, in sync with its remote tracking ref; `q_value` at `0ace363`, in sync with its remote.
- Uncommitted: `WORKING_CONVENTIONS.md` (untracked here, committed on `q_value`), `deeplearning_models/` (never staged), and `summary_paper.pdf` (untracked, not indexed).
- Paper repo: `main` at `89b451a`, in sync with `origin/main`; uncommitted `main.tex` (in-progress section comments, deliberately left out of commits).

## `UNDERSTANDING.md` list numbering and index row (2026-10-30 13:26 +05:00)

- **Numbering mismatch fixed.**
  The "Topics so far" list in `UNDERSTANDING.md` numbered the Active topics 1–4, but the body headings are §2–§5 (there is no §1), and the header says `N` follows the paper's section-file number.
  The list now reads 2–5.
  Verified by reading the list against the body headings after the edit; the body numbering was not changed.
- **Cross-references checked.**
  Every pointer into `UNDERSTANDING.md` found by grep already used body numbering: `NOTES.md` (§4, §2.4–2.9, §3.8), `qvalue_carryover.md` (§2.5–2.9, §4, §5), `../gw_research_paper/000_preamble.tex` (§3.4) and the `transform_utils.py` docstring ("Topic 2", which is §2.1).
  Only the `experiment_index.md` row was stale ("Active Topic 1" for the Step 1.1 material, now §3).
  The grep covered `*.md`, `*.tex` and `*.py` in this repo and the sibling paper repo; it would miss pointers phrased without "UNDERSTANDING", which were not searched for.
- **Index row rewritten.**
  The `experiment_index.md` row for `UNDERSTANDING.md` described only the §3 material and P.1.
  It now summarizes §2–§5, P.1, P.2 and T.1, with the `.tex` file each Active section documents.
  The index's "Last updated" line now carries the time and offset.
- **Not done.**
  No section content in `UNDERSTANDING.md` was reviewed or changed in this pass.
  The chapter and paper were not touched, so there is nothing to mirror.

## Diagnostic-statistics passage reworded in the paper, mirrored in the chapter (2026-11-01 05:50 +05:00)

- **Paper (`../gw_research_paper/002_problem-formulation.tex`, from "Two diagnostic statistics" onward).**
  Rewritten in simpler terms: `circ_r` and `std_ratio` each get their own short paragraph with a plain definition, the loss description for the other heads is its own paragraph, and the inclination exception is two sentences.
  "Detection head" corrected to "periodic head", and "non-periodic heads" to "the scalar heads (chirp mass, merger time and SNR)", since the sky head has its own loss.
  A test `pdflatex` run of the paper finished with no errors; the rendered PDF was not read.
- **Chapter mirrored (`thesis/chapter_phic_psi_degeneracy.{md,tex}`, §2).**
  Same rewrite in both formats, 21 lines changed in each.
  Differences from the paper are deliberate: the chapter names the statistic `std_ratio` throughout and never uses $\sigma_\text{head,target}$, and it keeps the `tf_normalize_unit` detail in the inclination sentence.
  The chapter `.tex` was not compiled on its own, because it is a fragment; the two files were checked only by diff.
- **Left as is.**
  The chapter still says "The inclination head is not trained with the circular loss, so only its ang_MAE baseline applies", while the paper has commented that clause out.
  No number or claim changed, so no claim-to-artifact appendix entry is affected.

## Prerequisite-study wording: two claims about the preference ratio corrected, seed-dependent numbers softened (2026-11-01 06:23 +05:00)

- **Two claims about the preference ratio did not hold.**
  The chapter (§3) said the ratio is "decaying monotonically toward ≈1.04–1.07× at edge-on, never crossing 1.0".
  Verified against `sweep_1_1_ratio_vs_iota.csv` (a single seed-42 run): on the cos ι > 0 side the ratio rises at 18 of 49 steps, so it is not monotonic.
  Sweep points within about 0.15 rad of ι = π/2 lie between 1.008 and 1.132 across both signs, so "1.04–1.07" described only some of them.
  The winning combination is consistent: combo B at all 50 points for cos ι > 0 and combo A at all 50 for cos ι < 0.
  "Never crossing 1.0" is true by construction (the ratio is max/min of the two correlations, `UNDERSTANDING.md` §3.5), so it carried no information and was dropped.
- **Paper (`../gw_research_paper/003_prereq_study.tex`, lines 1 to the curriculum paragraph).**
  Reworded in simpler sentences.
  The machine-precision std values, the "100-point" and "5,000-draw" sweep details and the $w(\text{edge-on})=0.1416$ figure were replaced by words, because the edge-on weight is sampling-sensitive (0.117 to 0.142 across seeds and draw counts, `UNDERSTANDING.md` §3.8) and no seed replication exists.
  The vague phrase "the simple two-point reference check clearing significance directly" was removed; the bullet now names the reference points ι = π/4 and 3π/4.
  The next paragraph's "this particular figure — so $0.1416$" was changed to refer to "the fitted edge-on value", since the number no longer appears.
  Not compiled: `main.tex` has this section commented out.
- **Chapter (`thesis/chapter_phic_psi_degeneracy.{md,tex}`, §3).**
  Only the preference-ratio bullet was changed, in both formats: the ratio "falls toward edge-on, where the sweep points lie between ≈1.0× and ≈1.1×".
  The chapter keeps its fuller numbers (std values with their log pointer, the sweep settings, $w(\text{edge-on})=0.1416$) as the detailed record.
- **Other docs.**
  `paper_summary.md` (std values removed; edge-on range softened) and `UNDERSTANDING.md` §2.4 (edge-on range softened) were updated in place.
- **Left as is, on purpose.**
  `original_vs_redo_comparison.md` lines 51–52 still read "≈1.04–1.07×" at edge-on; it is a dated comparison snapshot, so a dated addendum would be the only allowed change, and none was written.
  The chapter bullet's "clearing statistical significance directly" was not changed.
  The `.pptx` deck and the original experiment's documents were not checked.
- **Open.**
  The face-on range 1.62–1.65× and the bootstrap CIs also come from the single seed-42 run; they were kept in the paper and not reworded.
  `003_prereq_study.tex` from the curriculum paragraph onward has not been reworded.

## Paper §3 curriculum-weight paragraph reworded (2026-11-01 06:23 +05:00)

- **Paper (`../gw_research_paper/003_prereq_study.tex`, the curriculum paragraph after the figure).**
  The two long sentences explaining why the fitted weight is not used were split into seven short ones, with the same argument: the physics does not predict the edge-on drop, so it may be a real feature or a measurement artifact, and training therefore uses the analytic $\sin^2\iota$ weight, which commits only to zero weight at face-on.
  "Monotonically" was changed to "steadily toward edge-on", since $\sin^2\iota$ rises only on the face-on to edge-on half-range.
  The argument is the same as in `UNDERSTANDING.md` §3.8; no new claim and no number was added.
  Not compiled: `main.tex` has this section commented out.
- **Chapter not changed.**
  The chapter's §3 has no matching explanation paragraph, only the one-sentence summary already present, so there is nothing to mirror.
- **The commented-out population-balance line** (28.7% face-on, 32.7% edge-on) at the end of the paper's file was left commented, as it was.

## Edge-on dip in the fitted curriculum weight checked: a unit artifact (2026-11-01 11:35 +05:00)

- **Question.**
  `UNDERSTANDING.md` §3.8 and the paper say the fitted weight's edge-on dip "could be real or a measurement artifact" and that nobody had checked which.
  Reading `curriculum._jacobian_condition_number` suggested a candidate: the (R, δ) Jacobian has one row in raw-R units (a 200-sample projection sum) and one in radians, and a condition number changes when one row is rescaled.
- **Check.**
  New script `curriculum_dip_check.py` recomputes the curve, changing only how R enters the Jacobian: raw R (as shipped), R×0.01, R×100, and log R (dimensionless).
  50 sky draws, 40-point ι grid, seeds 42, 1 and 2, fixed reference (φc, ψ) = (0.5, 0.3).
  Output: `curriculum_dip_output/curriculum_dip_20261101_113235.{log,md}`.
- **Controls (both passed).**
  The raw-R variant reproduces `derive_w_iota`'s `w_raw` to 2e-16 (n_sky=50, n_iota=100, seed 42).
  w = 0 at face-on in every variant and seed.
- **Result (verified, toy model).**
  The shape of the shipped curve depends on the unit choice for R.
  At seed 42 the edge-on weight is 0.118 as shipped, 0.067 for R×100 and 1.000 for R×0.01, and the peak ι moves from 0.77 to 0.68 to 1.57.
  With log R the edge-on weight is 1.000 and the curve is monotone at all three seeds.
  **[Corrected 2026-11-01 12:05 +05:00: "monotone at all three seeds" is wrong. At 200 points the log-R curve peaks at edge-on but has one isolated decrease per seed; the numbers above came from the 40-point grid. See the 12:05 entry below.]**
  The R×0.01 variant is not dip-free at every seed (seed 2 gives edge-on 0.060), because the scale only moves where the crossover sits; only the dimensionless row removes it.
- **Reading.**
  Inferred: the dip is an artifact of the metric, not a real re-degradation near edge-on.
  Not shown: that the true weight is monotonic.
  The log-R curve is far more edge-concentrated than sin²ι (about 0.06 against 0.53 at ι≈0.8), and other dimensionless normalisations were not compared.
  Limits: toy detector model, one fixed reference point, no check against the real generator.
- **Consequences.**
  No trained model changes, since training used sin²ι throughout.
  The reason given for not using the fitted curve ("the dip may be real") no longer holds, but the fitted curve still cannot be adopted as shipped, because its shape is set by an arbitrary scale.
- **Not done.**
  The paper's "we could not tell which" in `003_prereq_study.tex` and the chapter's matching text were left unchanged.
  `UNDERSTANDING.md` §3.8 carries a dated change note; its original text was kept.
  No scale-free replacement weight was chosen or tested.
  **[Superseded 2026-11-01 12:05 +05:00: the paper paragraph, the chapter clause and `UNDERSTANDING.md` §3.9 were written afterwards; see the entry below.]**

## Edge-on dip check rerun at full resolution, with corrections to the 11:35 entry (2026-11-01 12:05 +05:00)

- **Why rerun.**
  The 11:35 run used 50 sky draws and a 40-point ι grid, below the prerequisite run's 200 and 200, so a claim in the paper should cite a run at the paper's own resolution.
  `curriculum_dip_check.py` now defaults to 200 and 200 and takes `--n-sky` and `--n-iota` for quick runs.
  Output: `curriculum_dip_output/curriculum_dip_20261101_115902.{log,md}`.
  The quick run (`..._113235`, already committed) is kept and superseded.
- **Controls (all three pass).**
  The raw-R variant reproduces `derive_w_iota`'s `w_raw` to 2.2e-16.
  w(face-on) is at most 2.8e-11 in every variant and seed.
  New Control 3: a hand-derived closed form for κ matches the numerical κ on an exactly periodic phase grid, with median relative error 3.2e-10 and max 1.3e-05 over 600 draws and 3 row scales.
- **Result at full resolution (verified, toy model).**
  Seed 42, shipped grid: edge-on w is 0.142 as shipped, 0.081 for R×100 and 1.000 for R×0.01, with the peak ι at 0.77, 0.68 and 1.57.
  With log R the edge-on weight is 1.000 and the peak is at edge-on in all three seeds, on both phase grids.
  R×0.01 is not clean at every seed: seed 2 has edge-on 0.097 and the peak at ι = 1.37.
- **Corrections to the 11:35 entry.**
  "Monotone at all three seeds" was wrong.
  At 200 points the log-R curve has exactly one isolated decrease per seed, at ι = 0.74, 1.21 and 0.97 (sizes 0.043, 0.40 and 0.14), identical on both phase grids; the 40-point grid had hidden them.
  A likely cause is a near-singular sky draw dominating the mean κ at that ι (inferred, not checked).
  The edge-on values 0.118, 0.067 and 0.060 quoted there came from the 40-point grid; the 200-point values are 0.142, 0.081 and 0.097.
  "About 0.06 against 0.53 at ι≈0.8" should read 0.50, since sin²(0.79) = 0.50.
- **New findings.**
  The closed form is κ + 1/κ = (p² + q² + 4)/(2|p|), where the raw-R factor N r / 2 sits in p; this is why the R scale sets the curve's shape.
  The shipped phase grid `np.linspace(0, 2π, n_Phi)` includes both endpoints, so the projections are not exactly orthogonal; against the closed form its κ is off by a median 3.7% (99th percentile about 100%), against 3e-10 on `endpoint=False`.
  Its effect on the fitted curve is modest (raw R, seed 42: edge-on 0.128 and peak 0.73 on the periodic grid, against 0.142 and 0.77 shipped), and the unit conclusion holds on both grids.
- **Edits this round.**
  `UNDERSTANDING.md`: §2.4 and §3.8 pointers, new §3.9 with the mechanism, numbers and limits.
  Paper `003_prereq_study.tex`: last paragraph reworded (the drop is an artifact; the check came after the training choice).
  Chapter (`.md` and `.tex`): one clause after the curriculum-weight sentence, plus a claim-to-artifact row.
  `experiment_index.md`: script row updated to the full-resolution output.
- **Not changed.**
  No trained model, and no code outside `curriculum_dip_check.py`.
  `curriculum.py` still has both flaws (mixed-unit Jacobian, duplicated phase endpoint); they are recorded, not fixed.
  No scale-free replacement weight was chosen.
- **Open.**
  Whether the log-R decreases come from near-singular sky draws.
  Whether any other dimensionless normalisation gives a different shape from log R.
  Whether `prereq_checks.py` shares the duplicated-endpoint grid; not checked.

## Gate-coverage wording corrected; post hoc gate readings on all four models (2026-11-30 10:50 +05:00)

- **Problem.**
  The paper (abstract, §8, conclusion) and the chapter said that no model passed the pre-registered gate, and §8 that there was no certified subset of any size.
  Verified against `preregistration_lam_retune.md`: Step 0 covers `poc_redo_b` and its control `poc_redo_a` only, so `tcn` and `cnn_attention` had never been put through it.
- **Check.**
  New script `diagnostic_gate_all_models.py` imports `std_ratio_gate` and its thresholds from `diagnostic_logvar_gate.py` and applies them to the four analysed Round-1 runs.
  Output: `diagnostic_output/diagnostic_gate_all_models_20261130_104835.{log,md,png,pdf}`.
- **Controls (both passed).**
  `mchirp` clears the gate in all four runs, and the `poc_a`/`poc_b` readings reproduce `diagnostic_logvar_gate_20260915_101447.md`.
- **Result (verified).**
  `poc_a`, `poc_b` and `tcn` fail (`tcn`: both heads).
  `cnn_attention` passes on both heads: 0 of 80 epochs outside [0.5, 2.0], late trends −0.00068 and −0.00064 per epoch, final std_ratio 0.683 and 0.758.
  Its scatter plots at epochs 40 and 80 show broadly spread predictions, not the flat bands of the λ=0.10 false pass; other epochs were not inspected.
- **Reading.**
  The pass is post hoc and certifies nothing: the criterion was not registered for this model, and Steps 1–3 are defined on combination angles it does not construct.
  The φc/ψ null is unaffected: `cnn_attention` shows no significant improvement over the shuffled null (p = 0.976 and 0.091).
- **Edited.**
  Paper `000_abstract.tex`, `006_results.tex`, `007_pre-registered-lambda-retune.tex` (new subsection), `008_discussion.tex`, `009_conclusion.tex`, `010_appendix1.tex`.
  Chapter `.md` and `.tex` (same changes, new §7.4).
  `experiment_index.md`, `run_commands.md`, `paper_summary.md`, and a dated addendum on `review_inheritance_map.md`.
  The "twelve readings" sentence was corrected too: eleven fail the thresholds and one passes them.
- **Not changed.**
  The commented-out contributions paragraph in `001_introduction.tex` still says the gate "failed for every model"; correct it before uncommenting.
  `closing_summary.md` and `original_vs_redo_comparison.md` already scope the gate to `poc_redo_b`.
  The slide deck was not edited.
  The `cnn_attention` entry above saying this redo "has certified nothing" stands: a post hoc pass is not certification.

## Stated reason for the gate's scope added to §7 (2026-12-06 14:59 +05:00)

- **Question.**
  Whether any document states why `cnn_attention` was not covered by the Step 0 gate.
  Searched the redo's records and scripts, commit `c652563`, `redo_procedure.md` and the original pre-registration.
- **Finding (verified).**
  No sentence names `cnn_attention`.
  The stated reason is the pre-registration's scope: the primary tests are `poc_redo_b`'s `combo_A`/`combo_B`, and `poc_redo_a` is the required control on the same trunk and λ.
  `cnn_attention` is baseline mode on another trunk, so it builds no combination angles and is not that control.
  This explains why it was not covered; it does not show the criterion could not be applied to it.
- **Edited.**
  One sentence added to §7 of the paper and §7.1 of the chapter (`.md` and `.tex`).
  The note that the λ = 0.01 readings predate the pre-registration was deliberately not added.


## `poc_a` and `tcn` identified as one configuration; paper and chapter reworded (2026-12-07 10:07 +05:00)

- **Question.**
  Whether `poc_a` and `tcn` differ in anything beyond the run, and whether the paper's model and configuration counts reflect that.
- **Finding (verified).**
  `diff` of `config_tcn.yaml` against `config_baseline.yaml` shows only `name` and `run_dir` differ.
  Both go through the same baseline-mode trainer path with the same head list.
  The two runs have identical 59-column `history.csv` structure, and `transforms.json` has the same hash in all four analysed runs.
  No shared-code commit falls between the two runs.
  Round 1 was therefore seven runs of six distinct configurations, and the four analysed runs are three configurations on two trunks.
- **Roles (verified, `redo_procedure.md` line 57).**
  `poc_a` is the registered control for `poc_b`; `tcn` is the screen entry for its trunk.
  The four-run set was inherited from the original investigation and re-validated on positive-control R² alone.
- **Run-to-run difference (verified from `analysis_output/analysis_report_20261019_125442.md`).**
  ψ circ_r 0.966 vs. 0.629 (COLLAPSE vs. ~); φ_c circ_r 0.532 vs. 0.836 (both XX).
  The cause is assumed to be nondeterminism (`deterministic_ops: false`) or data order, and is not confirmed.
- **Dropping `tcn` was considered and not done.**
  Inferred from the p-values in `bootstrap_output/bootstrap_ang_mae_20260916_113955.md`: the Bonferroni family would shrink from 12 to 9, the threshold would move from 0.00417 to 0.00556, and `poc_b`'s ι (p = 0.0052) would then survive.
  Keeping both runs avoids a post hoc verdict change.
- **Corrected in passing.**
  Paper §6.1 and §6.7 and the chapter's equivalents said `poc_a` was COLLAPSE-graded on φ_c and ψ.
  Table `tab:headline` grades `poc_a`'s φ_c as XX; only ψ is COLLAPSE.
- **Not examined, still open.**
  §6.4 says `tcn`/φ_c is the "sole monotonic-with-SNR improver" and that it "never stabilizes at any λ".
  `tcn` was run at λ = 0.01 only, and `snr_stratification_20260916_113730.md` also flags ψ as monotonic for `poc_b` and `cnn_attention`.
  The sentence is unchanged and needs its own check.
- **Deliberately left out of the paper (decision 2026-12-07).**
  The `cnn_attention` and `cnn_baseline` configs use `min_lr` 1e-7 where the `tcn`-trunk configs use 1e-6.
  `history.csv` has no learning-rate column, so whether the floor was reached is unknown, and settling it needs a rerun.
- **Edited.**
  Paper: `001_introduction.tex`, `004_methods.tex` (§4.2 and §4.3, including the "why both runs are kept" sentences), `005_diagnostics.tex` and `006_results.tex` (captions, §6.1, §6.7), `008_discussion.tex` (threats to validity).
  Chapter `.md` and `.tex` mirrored (§1, §4.2, Figure 5.4 and Table 6.1 captions, §6.1, §6.7, §8.3 bullet).
  Records: `experiment_index.md`, `paper_summary.md`, `run_commands.md`.
  The user's uncommitted edit on `004_methods.tex` line 35 and `main.tex` were not touched.
- **Verified.**
  Paper test compile (committed `main.tex` plus current section files, scratchpad): 15 pages, no errors or undefined references, one existing overfull hbox.
  Chapter body compiled through a wrapper: 26 pages, no errors or undefined references.

## Status propagated to the other md files (2026-12-07 10:45 +05:00)

- **Updated in place (living docs).**
  `paper_summary.md` (counts, λ scope, `poc_a`/`tcn` grading sentence, inclination sentence, uniform-battery sentence, new limitations bullet), `UNDERSTANDING.md` (§4.3 ranking sentence, topic list, new §4.4), `experiment_index.md` (header stamp, open-items paragraph reflowed to one sentence per line), `run_commands.md` (note before Stage 2b), `redo_procedure.md` (dated addendum after the status paragraph).
- **Dated addenda only (snapshots).**
  `closing_summary.md` (counts, and `poc_a`'s φ_c is XX, not COLLAPSE), `qvalue_carryover.md`, `original_vs_redo_comparison.md`, `review_inheritance_map.md`.
- **Not touched (no affected statement).**
  `preregistration_lam_retune.md` (covers `poc_a` and `poc_b` only), `comments.md`, `formulae_reference.md`, `deep_comparison_task.md` (task specification).
- **Not updated.**
  The `q_value` copy of `qvalue_carryover.md` (`PHIC_PSI_CARRYOVER.md`) does not carry the new addendum.

## §6.4 SNR sentence corrected (2026-12-13 14:29 +05:00)

- **Old claim.**
  `tcn`/φ_c is the "sole monotonic-with-SNR improver", dismissed because its std_ratio "never stabilizes at any λ".
- **Findings (verified against `snr_output/snr_stratification_20260916_113730.md` and `snr_stratification.py`).**
  `monotonic` means the angular MAE does not rise from the low to the mid to the high SNR tercile.
  Three of the eight φ_c/ψ combinations pass it: `tcn`/φ_c, `poc_b`/ψ and `cnn_attention`/ψ, so "sole" held only within φ_c.
  `tcn` was run at λ = 0.01 only, so "at any λ" was false.
  The high-SNR margins over chance are +0.0209, +0.0039 and +0.0109 rad, all far below the 0.10 rad floor.
  `tcn`/φ_c terciles are 1.6321, 1.5739, 1.5499 rad; `poc_a`/φ_c, the same configuration, reads 1.5686, 1.5521, 1.6001 rad.
- **Why the gate argument was dropped.**
  It used a post hoc gate failure to discard one trend, while the paper says a post hoc pass certifies nothing and the null does not rest on the gate.
  The replacement rests on effect size and on the failure to reproduce in the repeat run.
- **Edited.**
  Paper `006_results.tex` §6.4; chapter §6.4 (`.md` and `.tex`); `experiment_index.md`; dated addendum in `original_vs_redo_comparison.md`.
  This closes the §6.4 item left open on 2026-12-07.

## Paper §2 brought in line with §3 on the edge-on dip (2026-12-13 15:17 +05:00)

- **Problem.**
  Paper §2 still said the fitted weight's edge-on decline "cannot be distinguished from an artifact", while §3 says a later check found that it is one.
- **Which is right (verified).**
  §3: see the 2026-11-01 12:05 entry and `UNDERSTANDING.md` §3.9 (`curriculum_dip_output/curriculum_dip_20261101_115902.md`).
- **Edited.**
  `002_problem-formulation.tex` in `../gw_research_paper`: five sentences replaced by three that state the training weight and point to §3, so the history is told in one place.
  The chapter already states the artifact and is unchanged.
  No result changes; training used w(ι) = sin²ι throughout.

## Three small paper fixes in §4 and the appendix (2026-12-13 15:18 +05:00)

- **Edited, in `../gw_research_paper`.**
  `004_methods.tex`: removed a stray "an" before "independent circular-loss heads", and filled in the Tcn's missing receptive-field value.
  `010_appendix1.tex`: eight hand-typed section numbers replaced by `\ref` to section labels.
  One of them, §5.2 for the gradient-chain numbers, pointed to a subsection that does not exist; it now resolves to §V-A.
- **Receptive field (verified).**
  8191 samples for the default `tcn` trunk (stem kernel 7, stride 2; ten blocks of two kernel-3 convolutions, dilations 1 to 512).
  A trace of input connectivity shows all 2048 output positions see the whole 4096-sample window.
- **Not changed.**
  The comment in `src/gwml/models/trunks/tcn.py` and `docs/models/tcn.md` still give about 4092 samples, which counts one convolution per block.
  The chapter has no matching wording.

## §5 walk-through and documentation sweep (2026-12-13 23:46 +05:00)

- **Scope.**
  Paper §5 (`005_diagnostics.tex`) checked against its artifacts and code, written up as `UNDERSTANDING.md` §5.5–5.8, and the other docs in this directory brought up to date.
  The presentation deck was left out on request.
- **Numbers in paper §5 (verified).**
  The label resultants, the six gradient norms and the three control ranges match their artifacts.
- **Gradient-trace coverage (verified, source).**
  Checks 4 and 6 load `config_poc.yaml` only, so the trace covers `poc_b` and not the other three runs.
  The chapter, `paper_summary.md` and the earlier summaries said the four ungated methods ran on all four runs.
- **One-step perturbation comparison (verified for the code, inferred for the cause).**
  Only the φc/ψ head weights and combo log-variances are updated, so the chapter's "periodic heads move far more than the scalar control" compared stepped heads with an unstepped one.
  `mchirp`'s small change is most likely the batch-norm statistics updating.
  The sentence was removed from the chapter.
- **"Healthy inclination-head baseline".**
  Contradicts the head's partial mode collapse; reworded in the chapter.
- **Label figure.**
  Three panels cut off about half the samples; the chapter caption now says so, the script is unchanged.
  The dataset itself is fine: declination spans both hemispheres and the sky is isotropic.
- **Paper §2 and `UNDERSTANDING.md` §2.1.**
  §2.1 still said the training normalization departs from the paper's formula; the paper now states the squared-norm clamp, so §2.1 was rewritten.
- **Stale statuses.**
  The inclination scatter and the throwaway histogram had both been run; index rows corrected, `model_labels.py` row added.
- **Unaffected.**
  The φc/ψ null: collapse inspection, the bootstrap and the stratifications did run on all four runs.
- **Not done.**
  No edit to the paper repository, no training or evaluation run, nothing committed.

## Paper brought in line on gradient-trace coverage (2026-12-14 09:53 +05:00)

- **Edited, in `../gw_research_paper` (uncommitted).**
  `000_abstract.tex`, `006_results.tex`, `008_discussion.tex` and `009_conclusion.tex`: the gradient trace is stated to cover `poc_b` only.
  `005_diagnostics.tex`: names `poc_b` as the only traced checkpoint, and no longer calls the inclination head a healthy baseline.
- **Also in the chapter (`.md` and `.tex`).**
  One sentence in §8.1 that the earlier pass missed, because it writes "gradient-chain" with a hyphen: the exclusion of an implementation bug is now limited to `poc_b`'s combination construction.
- **Check (verified).**
  `latexmk` build of the paper: 15 pages, no errors or undefined references.
  Graphics were in draft mode, from the uncommitted change in `main.tex`, so figures were not checked.
- **Left alone.**
  The uncommitted `000_preamble.tex` and `main.tex` changes, which predate this session.

## Paper tables generated from run outputs; trunk-screen table added (2026-12-14 10:30 +05:00)

- **New.**
  `scripts/make_tables.py` writes the paper's five numeric tables; the section files `\input` them.
  The new one, the Round-1 screen, is in paper §4 and chapter §4.2, and replaces the inline R² triples.
- **Existing tables unchanged (verified).**
  Before the swap, the generated rows of the headline, bootstrap, sky and gate tables were identical to the typed ones.
- **Screen table convention.**
  Final-epoch (80) values from `history.csv` for every column.
  §5 quotes the control R² at best weights, so the two differ (`cnn_attention` SNR 0.720 here, 0.749 there); the caption says so.
  The down-selection numbers already in the text were final-epoch (**verified**).
- **Build (verified).**
  The paper builds (15 pages); the chapter fragment builds inside a wrapper that moves its `\usepackage` lines into a preamble.
  On its own it stops at `\usepackage before \documentclass`, as the committed version also does.
- **Not generated.**
  The chapter's other tables are still typed; the paper's population table and appendix map hold no run results.

## Registry and sync for paper figures and tables (2026-12-14 10:37 +05:00)

- **Pattern.**
  Taken from the GRB project's `codes-for-paper/` (read only): generators write inside the research repo, a registry maps each file to its place in the paper, and one script copies.
- **Changed from the entry above.**
  `make_tables.py` no longer writes into the paper; its tables live in `tables_output/generated/` and are copied to the paper's `generated/`.
  `collect_figures.py` and `figures_registry.yaml` are replaced by `sync_paper_assets.py` and `paper_registry.yaml`.
- **Added beyond the reference.**
  `--check`, which also flags a figure or typed table the registry does not list.
- **PyYAML.**
  Declared in `pyproject.toml` but absent from this venv, so the old collect script could not run here; installed with `uv pip install`, on the author's instruction, without changing `pyproject.toml` or `uv.lock`.

## `poc_b` reconstruction caveat corrected; three chapter fixes (2026-12-23 14:01 +05:00)

- **No ground-truth branch reconstruction in the bootstrap (verified, source).**
  `bootstrap_ang_mae.py` passes `trainer.predict` output to `transforms.inverse`, which for periodic heads is a plain `arctan2` on the raw head (`src/gwml/data/transforms.py`, `inverse_head`).
  `reconstruct_phic_psi` (A.8) is called only from the two `validation_script.py` files.
  `poc_b` has raw `coa_phase`/`polarization_angle` heads; poc mode builds the combinations from them (`trainer.py`, `_build_combo_vectors`).
- **The numbers agree (verified, arithmetic).**
  Truth-assisted choice among the four φc branches would bring an uninformative predictor to π/8 ≈ 0.39 rad; `poc_b` reads 1.572 against chance 1.571.
- **The real limitation (inferred, checked by an ad hoc simulation not kept in the repo).**
  2φc ± 2ψ is unchanged by (φc + π, ψ) and (φc + π/2, ψ + π/2), so poc-mode training does not tie the individual heads to the true branch.
  A model that learned both combinations exactly, with a branch independent of the truth, scores π/2 and π/4 on the individual angles, which is chance (simulation: 1.569 and 0.788 rad).
  So `poc_b`'s individual-angle results (collapse table, bootstrap, SNR and inclination stratification) say nothing about the combinations.
  The evidence for `poc_b` is the flat combo loss, itself UNINTERPRETABLE under the gate, and the near-constant collapse of both heads (circ_r 0.971, 1.000), which forces near-constant combinations.
  The ridge test remains the direct check.
- **Corrected in place.**
  Chapter §8.3 and appendix (`.md` and `.tex`), paper `008_discussion.tex`, `paper_summary.md`, `experiment_index.md`.
  Dated addenda in `closing_summary.md`, `original_vs_redo_comparison.md` and `deep_comparison_task.md`.
  `preregistration_lam_retune.md` is untouched, and its Step 1 already had this right: `poc_b`'s individual heads get no individual gradient, so it prescribed a bootstrap on the combination angles instead, gated behind Step 0, which never passed.
  That combination-angle bootstrap, run post hoc, would be the cheapest direct test (not run; needs the GPU machine).
- **Chapter §6.5 (and paper).**
  "Combo loss flat for every model" narrowed to `poc_b`, the only model that trains on or logs the combinations; the std_ratio failure signature scoped to `poc_a`, `poc_b` and post hoc `tcn`, with `cnn_attention` passing the gate and still at chance (`diagnostic_output/diagnostic_gate_all_models_20261130_104835.md`).
- **Chapter §6.6 (and paper).**
  `cnn_attention` reads DIRECTIONAL on φc and ψ in `perturbation_trace_early_20260916_114129.md` (t = −0.56, +0.94); now reported per case, carrying no weight.
- **Chapter §6.7.**
  The `tcn`/φc edge-on deviation (−0.0457) no longer attributed to "the model with the unresolved std_ratio pathology", since `poc_a` and `poc_b` fail the gate too; it is worse than chance and `poc_a`, the same configuration, reads +0.0028.
  The paper has no such sentence.
- **Not done.**
  Nothing committed, no training or evaluation run.

## External audit checked; real-generator combination check; two GPU scripts prepared (2026-12-23 15:10 +05:00)

- **Audit.**
  `antigravity_audit/ANTIGRAVITY_AUDIT.md` (2026-12-21), an independent read of this directory without access to `src/gwml/`, `runs/` or the dataset.
  Its C3 is the branch-reconstruction error corrected in the entry above, found independently.
- **C1, inverted combination assignment (verified, real generator).**
  `pycbc_combo_check.py` follows `ml-gw-search/mlgwsc-1/gen.py` (IMRPhenomD, f_lower 20 Hz, H1/L1 `project_wave`) and sweeps one combination with the other fixed.
  The strain depends on combo_A (2φc+2ψ) where cos ι > 0 and on combo_B where cos ι < 0; at ι = 0.05 the sweep spreads are 1.0000 vs 0.0000, at π/4 0.9996 vs 0.0294 (`pycbc_combo_check_output/pycbc_combo_check_20261223_150143.md`).
  The toy model in `curriculum.py` gives the same numbers to four decimals, so the audit's handedness worry does not apply; the toy model was right and Step 1.1 misread it.
  `prereq_checks.py`'s own ι = 0 harness already held 2φc+2ψ fixed and found the signal constant, which contradicts its sweep verdict.
  `config_poc.yaml` (and both λ retunes) weight combo_B fully for cos ι ≥ 0 and combo_A by sin²ι, i.e. the observable combination gets zero weight face-on and 0.5 at 45°.
  Why the sweep picked combo_B (Pearson correlation on a wrapped angle, scale-blind, duplicated endpoint) is the audit's explanation, **not checked**.
- **C2, exact 4-fold invariance (verified, real generator).**
  Strain change under (φc+π, ψ) and (φc+π/2, ψ+π/2) is at most 8e-15 relative; single shifts negate it (control, exactly 2).
  So the individual angles cannot be learned at any ι or SNR; the baseline-mode nulls are expected by construction.
  With the `poc_b` result above, nothing in the ungated battery tests whether 2φc ± 2ψ is recoverable; that rests on `poc_b` alone, trained with the inverted assignment.
- **M1, std_ratio (verified for `poc_b` ψ only).**
  Raw ψ norms in the Check 6 log are 0.75–0.83; a constant vector near (−0.37, −0.72) gives r·|sin(θ₀ − π/4)| ≈ 0.25, the gate's 0.251.
  The low reading is the collapse angle, not a shrinking norm; `poc_a`/`tcn` not checked (needs `history.csv` and predictions).
- **m1 (verified).** Fig. 5.2 has seven panels and legend labels φc ± 2ψ from `diagnostic_checks.py`'s own label table.
- **M2 (inclination, cos ι): plausible, untested.** `analysis_output/scalar_predictions_20261019_125442.npz` holds no inclination predictions.
- **Not checked:** M3, M4 (single seed, `min_lr` and down-selection already on record), m2, m4–m7.
- **Changed.**
  Chapter §6.5 (std_ratio sentence), Fig. 5.2 caption, a new first bullet in §8.3 and two appendix rows, `.md` and `.tex`; paper `006_results.tex` and `008_discussion.tex` (paper builds, 15 pages).
  The conclusion sections are not rewritten yet; that waits for the two GPU results.
- **New scripts.**
  `combo_bootstrap.py` (combination-angle permutation test, observable vs. unobservable combination by sign of cos ι, in bands) and `inclination_cos_eval.py` (cos ι recovery), sharing `posthoc_common.py`; both include an mchirp positive control and `combo_bootstrap.py` a reproduction check of the 2026-09-16 individual numbers.
  Dry-run on CPU with synthetic predictions that learn only the observable combination with random branches: observable z ≈ +100; the unobservable control stayed near chance (z −0.5 to −0.1) for three runs but read z = +3.1 pooled and +2.4 face-on for `poc_a`, not explained (probably a random-number artefact of the synthetic data, **not checked**). So the test detects what the individual-angle test cannot. Not run on the checkpoints.
  `.gitignore` negations added for `pycbc_combo_check_*.log` and `combo_bootstrap_*.log`.
- **Not done.** Nothing committed; no training.

## Paper repair started; the two post-audit evaluations run on the GPU workstation (2026-12-24 21:15 +05:00)

- **Context.**
  Work moved to the GPU workstation (`sarl-gpu-ws-1`, two RTX 4090s); target submission is Monday 2026-12-28.
  Order of work: these evaluations, the Step 1.1 sweep fix, a recoverability ceiling, a new pre-registration, a learnability control, the corrected retrain, then the paper.
- **Controls (verified).**
  Both scripts read the Round-1 checkpoints: `mchirp` passes in all four runs (z = +99 to +106; R² 0.921 to 0.961), and the individual φc/ψ ang_MAE reproduce the 2026-09-16 report within 5e-4 in all four.
- **Combination angles (verified, `combo_bootstrap_output/combo_bootstrap_20261224_165242.md`).**
  Observable combination, pooled, observed ang_MAE against chance ≈ 1.571 rad: `poc_a` 1.585 (z = -1.32, p = 0.905), `poc_b` 1.560 (z = +0.22, p = 0.412), `tcn` 1.552 (z = +2.28, p = 0.0138), `cnn_attention` 1.572 (z = -0.57, p = 0.716).
- **`tcn` is not claimed as recovery.**
  The report's automatic verdict line says it "beats" its null at p < 0.05, uncorrected.
  It misses the Bonferroni threshold for four runs (0.0125), its margin of 0.027 rad is below the 0.10 rad floor, and `poc_a`, the same configuration, reads z = -1.32.
- **What this does not show.**
  Three of the four runs never trained on the combinations, and `poc_b` trained with the inverted assignment and is collapsed (circ_r 0.894 and 0.899 on the predicted combinations).
  Whether 2φc ± 2ψ is recoverable stays **unknown**.
- **cos ι (verified, `inclination_output/inclination_cos_20261224_165336.md`); answers audit M2.**
  All four runs carry a real but very small per-sample signal in cos ι: Pearson r = +0.040, +0.046, +0.047, +0.060, permutation p = 0.0042, 0.0004, 0.0009, 0.0001, all below 0.0125.
  sin ι reads r between -0.007 and +0.004, the expected null of the negative control.
  abs(cos ι) reads null in all four (p from 0.26 to 0.67), so the signal is in the sign of cos ι and not in how face-on the system is (**inferred**).
  R² on cos ι is about -0.9 to -1.3, so the head is useless as a predictor.
- **Consequence for the text.**
  "Partial mode collapse" stays, but "neither clean noise nor a small recoverable signal" and "largely independent of the true value" are too strong.
  The supported wording: partly mode-collapsed, with a statistically real, practically negligible dependence on the sign of cos ι.
  The paper and chapter are not edited yet.

## Step 1.1 redone with a valid measure; the inversion explained (2026-12-24 21:19 +05:00)

- **Result (verified, `combo_sweep_output/combo_sweep_20261224_211742.md`).**
  2φc+2ψ is the better-constrained combination at every tested cos ι > 0 and 2φc−2ψ at every cos ι < 0.
  This is the opposite of the September Step 1.1 verdict, and it agrees with `pycbc_combo_check.py`.
- **Closed form.**
  The dominant-mode strain is one term rotating with 2φc+2ψ, amplitude proportional to (1+cos ι)²/2, plus one rotating with 2φc−2ψ, amplitude proportional to (1−cos ι)²/2.
  Their amplitude ratio is ((1+cos ι)/(1−cos ι))²: infinite face-on, 1 edge-on, and already about 34 at ι = π/4.
  The toy model matches it to 3e-16 and the real generator to 2.4e-5.
- **Why September's sweep read it backwards (verified, reproduced).**
  The old score reproduces B/A = 1.622 at ι = 0.05, the paper's "1.62".
  At that point sweeping 2φc−2ψ moves the strain phase by 2.8e-7 rad and sweeping 2φc+2ψ moves it by 1.8 rad.
  A Pearson correlation discards that size, and the large change is wrapped, which lowers its linear correlation.
  Removing the duplicated phase-grid endpoint lowers the ratio to 1.225 but does not change the winner, so the correlation measure is the cause and the endpoint only inflated it.
- **Consequences.**
  Paper §3 (both bullets, the ratio numbers, Fig. sweep) and §4.3's assignment sentence are wrong and need rewriting; the same holds in the chapter.
  The new figure is `combo_sweep_output/combo_sweep_20261224_211742.{png,pdf}`.
  The paper registry still points to the old figure until §3 is rewritten.
- **Kept as the record.**
  `prereq_checks.py`, `sweep_1_1_ratio_vs_iota.*` and `config_poc.yaml` are unchanged except for a superseded note in the script's docstring.

## Recoverability ceiling: the combination is in the strain, and the networks miss it (2026-12-24 21:44 +05:00)

- **Question.**
  How well could any method recover the observable combination (2φc+2ψ for cos ι ≥ 0, 2φc−2ψ for cos ι < 0) from this dataset's strain?
- **Method.**
  Exact Bayesian posterior by importance sampling on the first 1,000 validation events, with the dataset's own strain, noise spectrum, waveform model and priors (`ceiling_prepare.py`, `ceiling_posterior.py`).
  The estimate is the direction of the posterior mean of e^{iA}, which is optimal under the circular loss, so no network can beat it on average.
- **Result (verified, `ceiling_output/ceiling_20261224_214506.md`); chance is 1.571 rad.**
  Masses and sky known: 0.165 ± 0.005 rad.
  Masses known: 0.538 ± 0.019.
  Sky known: 0.706 ± 0.018.
  Nothing known, the actual regression task: **0.890 ± 0.023** (face-on 0.869, edge-on 0.948, loudest SNR third 0.793).
- **Controls (all pass).**
  Labels read back from the noise-free strain to 0.008 rad median; at SNR 40 with masses and sky known, face-on error is 0.041 rad; achieved and predicted mean cos Δ agree in every case (z between -0.08 and +1.11).
- **A failed control on the way.**
  A first version assumed flat noise and failed calibration when the masses were unknown (z = +4.46 with sky known).
  The whitened noise has about two thirds of its in-band power at 20–25 Hz; using the measured spectrum fixed it.
  That run was stopped by a time limit before its last case, and its output was deleted.
- **What it means.**
  The four September runs score 1.552 to 1.585 rad on the same quantity (`combo_bootstrap_output/combo_bootstrap_20261224_165242.md`), so about 0.68 rad of achievable margin is not extracted.
  The claim that the combinations are not recoverable from this strain is **false** for this dataset; the supported claim is that these regression setups do not recover them.
  The individual-angle nulls are unaffected: the exact symmetries make those unlearnable.
- **φc in this dataset is a 20 Hz reference phase, not a phase at coalescence (verified, ad hoc PyCBC check).**
  At fixed `coa_phase`, the phase at merger changes by about 2.6 rad between (35, 25) and (35, 26) M☉.
  Over the prior, the chirp-mass error that shifts it by 1 rad is roughly 0.1 to 0.4 M☉ (approximate, nearest-neighbour gradients), while the networks' chirp-mass MAE is 0.98 to 1.42 M☉.
- **Working hypothesis (inferred, not tested).**
  The networks fail because the target needs a mass-dependent phase correction finer than their mass resolution.
  Test: train on the same combination referenced at merger, with the H1 signal phase as positive control.
- **Consequence for the paper.**
  The central claim must change from "not recoverable" to "recoverable in principle, not recovered by these networks"; "coalescence phase" also needs a definition at 20 Hz.

## Ceilings for three targets; the retrain pre-registered and its code written (2026-12-24 21:54 +05:00)

- **Ceiling rerun with three targets (verified, `ceiling_output/ceiling_20261224_214506.md`).**
  It reproduces the 21:35 run digit for digit on the 20 Hz combination, so it replaces that report; all controls pass.
  Nothing known: H1 signal phase at merger 0.603 ± 0.017 rad, combination referenced at merger 0.800 ± 0.022, combination at 20 Hz 0.890 ± 0.023.
- **What this does to the 20 Hz hypothesis.**
  The 20 Hz reference costs only 0.09 rad of achievable error, so it hides little information.
  If it defeats the networks, the reason is that the target is a rapidly varying function of the masses (**inferred**, to be tested by arm M against R).
- **Pre-registration.**
  `preregistration_retrain.md`: arms H (positive control), M, R, P on `cnn_attention` and `tcn`, seeds 101/202/303, plus six noise-free runs that are descriptive only.
  It is a draft until the author approves it; no campaign run has been started.
- **Code.**
  `retrain_targets.py` (targets agree with the ceiling inputs exactly), `retrain_train.py`, `retrain_evaluate.py` (scoring self-test passes on chance, recovered and collapsed synthetic predictions), `retrain_run_all.sh` (two-GPU queue, resumable).
  Each arm was wiring-tested for 2 epochs on 512 events and the outputs deleted.

## Retrain pre-registration approved and frozen; campaign started (2026-12-24 22:44 +05:00)

- The author approved `preregistration_retrain.md` as written; only its status line changed.
- The 30-run queue (`retrain_run_all.sh`) was started on both GPUs right after the freezing commit.

## Retrain campaign finished and scored: noisy combination null, but the phase control failed too (2026-12-25 03:31 +05:00)

All 30 runs completed without a crash or restart.
Sources: `retrain_output/retrain_eval_20261225_032314.md` (registered rules), `retrain_output/retrain_eval_trajectories_20261225_032735.md` (full trajectories, share of the achievable margin, figures), `retrain_output/retrain_eval_final_20261225_032752.md` (final-epoch weights, exploratory).

- **Registered verdicts, noisy runs (verified).**
  M, R and P: no seed is significant on either trunk (18 runs, smallest p = 0.129).
  H on `tcn`: null in all three seeds, `circ_r` 1.00, a collapse.
  H on `cnn_attention`: not reproducible; seed 303 recovers (1.430 rad), seed 101 is significant but below the floor (1.517), seed 202 is not significant at the registered level (1.550, p = 0.047).
- **Consequence.**
  The control is not recovered on either trunk, so by the registered rule the nulls on M, R and P say nothing about the combination.
  The corrected assignment did not rescue September's design (arm P), and the paper cannot claim that the combination is unrecoverable.
- **Noise-free runs (descriptive, one seed each).**
  H is read almost perfectly: 0.157 rad (`cnn_attention`), 0.096 rad (`tcn`).
  M is partly learned by `tcn` (1.099 rad, validation loss still falling at epoch 80) and not by `cnn_attention` (1.566).
  R is learned by neither (1.582, 1.570).
  The report labels H and M on `tcn` "detected, below the criterion" only because the SNR-ordering rule has no meaning without noise.
- **What the trajectories show.**
  `cnn_attention` memorizes in every noisy run: periodic training loss ends at 0.17–0.62 while validation stays at 0.81–1.01.
  `tcn` does the opposite: its noisy training loss never leaves 0.98–1.00, so it does not fit even the training set.
- **Checkpoint rule hides part of the control (exploratory).**
  Total validation loss selects epochs 15–21 on `cnn_attention`, before the H1 phase is learned.
  At the final epoch H reaches 1.402, 1.532 and 1.340 rad and improves with SNR in all three seeds, still far from the 0.603 ceiling, and mchirp R² falls below 0.9 in at least one seed.
  M, R and P stay null at the final epoch as well.
- **Reading (inferred).**
  Two separate difficulties: noise at SNR 7–15 with 25,000 fixed training events defeats even the plain phase, and the 20 Hz reference defeats the networks even without noise.
  The second rests on one seed per trunk.
- **Open.**
  Whether fresh noise each epoch lets the control pass; this would be an exploratory arm and needs the author's decision.

## Exploratory fresh-noise arm started (2026-12-25 13:38 +05:00)

- The author approved nine exploratory runs: H, M, R on `cnn_attention`, seeds 101/202/303; rules frozen beforehand in `exploratory_fresh_noise.md`.
- The re-drawn noise was checked before launch (**verified**, ad hoc, no artifact): standard deviation 31.66 against 31.67 stored, power in 16 frequency bands within 0.7%, correlation between two draws 0.0002.
- Scoring uses the final epoch, fixed in advance; the registered verdicts stand whatever the outcome.

## Paper §3 rewritten with the corrected assignment (2026-12-25 13:42 +05:00)

- Paper repo commit `main-minor-23`: §3 now holds the corrected sweep and its figure, the correction to the original sweep, the best achievable error and the curriculum weight; §4 states that `poc_b` was trained with the inverted assignment; the appendix map and `scripts/paper_registry.yaml` point at the new figure and at the ceiling report.
- Still carrying the old claims: abstract, §1, §2 (hypothesis wording, ψ range, meaning of φc), §6, §7, §8, §9. They wait for the fresh-noise result and the author's decision.
- The thesis chapter is not mirrored yet (open item).

## Fresh-noise arm scored: the phase control passes, the combination is still not learned (2026-12-25 14:46 +05:00)

Exploratory, by the rules of `exploratory_fresh_noise.md`; all nine runs finished without a crash.
Sources: `retrain_output/retrain_eval_fresh_final_20261225_144340.md` (primary, final epoch), `retrain_eval_fresh_20261225_144450.md` (lowest total loss, same verdicts), `retrain_eval_fresh_trajectories_20261225_144635.md` (trajectories, share of the achievable margin, figures).

- **H recovered in all three seeds (verified):** 0.972, 1.000, 0.984 rad against 0.603 ± 0.017 achievable and 1.571 for chance, improving with SNR; 57–59% of the achievable margin.
  Training and validation loss fall together to 0.53–0.55, so the memorization is gone; both are still falling at epoch 200.
- **R null in all three seeds (verified):** 1.577, 1.582, 1.578 rad; achievable 0.890.
- **M not reproducible (verified):** seed 202 is significant but below the 0.10 rad floor (1.523 rad, p = 0.0002), seeds 101 and 303 are null (1.575, 1.587).
  Seed 202 reaches its lowest validation loss at the last epoch, so the start of learning cannot be excluded.
- **Reading (inferred).**
  On `cnn_attention` the noise failure of the registered campaign was a training-set problem: the network reads carrier phase from noisy strain once it cannot memorize the noise.
  The combination still fails with a working control, so its null on this trunk is now informative: the networks do not turn phase into 2φc ± 2ψ within this budget.
  The noise-free runs agree for R on both trunks.
- **Limits.**
  Exploratory, one trunk, 200 epochs; noise re-drawing, epochs and plateau patience changed together; `tcn` has no passing noisy control.

## Decisions: main claim agreed, `tcn` fresh-noise runs added (2026-12-25 16:20 +05:00)

- **Main claim, agreed by the author.**
  The combination 2φc ± 2ψ is present in the strain (0.890 rad achievable against 1.571 for chance); the regression networks tested here do not recover it, even where they read the signal's phase; the individual angles cannot be recovered from the strain by any method.
  It replaces the September claim that the angles and their combinations are "not recoverable", and it stands unless the runs below recover M or R.
- **Fresh-noise test labelled exploratory in the paper**, with its limits stated.
- **Nine `tcn` fresh-noise runs approved**; dated addendum in `exploratory_fresh_noise.md`, written before launch.
  No further training after these.
- **Record gap closed.**
  The check of the re-drawn noise, so far only quoted in these notes, now has a script and a report: `fresh_noise_check.py`, `retrain_output/retrain_eval_fresh_noise_check_20261225_162025.md`.

## Paper rebuilt around the agreed claim (2026-12-25 16:25 +05:00)

- Paper repo commit `main-minor-24`: new abstract, introduction answer, discussion and conclusion; new section "Corrected Retrain with a Phase Control" (`0075_corrected_retrain.tex`); §6 renamed to the first campaign; appendix map extended.
- **Individual angles (inferred from the verified symmetries, exact argument).**
  The strain is the same for φc and φc+π, and for (φc, ψ) and (φc+π/2, ψ+π/2), and the priors are uniform, so the mean angular error on φc is exactly π/2 and on ψ exactly π/4 for every estimator.
  The September nulls on the individual angles were therefore guaranteed and carry no information about the networks.
- **Inclination section corrected**: the claim "no small real signal" is replaced by the weak cos ι correlation (0.040–0.060, p ≤ 0.0042; `inclination_output/inclination_cos_20261224_165336.md`).
- **New generated table** `tab_retrain` from the pinned result files through `scripts/make_tables.py`; the paper sync check passes.
- **Pending**: the `tcn` fresh-noise outcome (marked with a comment in `0075_corrected_retrain.tex`, table source to be re-pinned); the title still says "null result" and is the author's to decide; remaining audit items M3, M4, m1–m7; thesis chapter not mirrored; full number trace and hostile read-through.

## Remaining audit items settled, paper title changed (2026-12-25 18:31 +05:00)

Each open item of `antigravity_audit/ANTIGRAVITY_AUDIT.md` is marked fixed, disclosed or not adopted; evidence in `audit_items_output/audit_items_20261225_182908.md` unless named.

- **M3, loss weighting: disclosed in the paper (§4.5).**
  The ~1.35 plateau of the combination weights is 1/0.75, the optimum for a loss at chance with mean curriculum weight 0.75 (**verified**, arithmetic and histories).
  `mchirp` reaches the clamp in every run and `merger_time` in most; `snr` does not on noisy `tcn`, so the audit's statement is too general there (**verified**).
  The imbalance does not by itself prevent phase learning, because the H target is learned under the same weighting without noise and, on `cnn_attention`, with fresh noise (**inferred**).
- **M4.4, learning-rate floor and warm-up: disclosed in the paper (§4.5), no rerun needed.**
  The schedule was replayed from the logged `val_loss`; control: the replay matches the logged rate at every epoch in 30 of 30 retrain runs (**verified**).
  In September only `cnn_attention` (last 13 epochs) and `cnn_baseline` (last 17) went below 1e-6; the `tcn`-trunk runs never reached their floor.
  This replaces the 2026-12-07 decision to keep the difference out of the paper, which rested on its effect being unknown.
  `resnet1d` was also the only trunk with warm-up (5 epochs).
  The retrain uses 1e-6 and no warm-up on both trunks.
- **M4, other points:** single seed, missing phase control and missing bound are answered by the retrain and the ceiling; the ι prior and the threshold-free down-selection are stated in the paper.
- **m1: fixed.** `diagnostic_checks.py` imports `COMBO_LABELS`; Figs. 5.2 and 5.3 regenerated with 2φc ± 2ψ.
- **m2: disclosed.** Corrected 2026-12-25 18:39 +05:00: an earlier version of this line and of the paper named overfitting to the single batch as a possible cause.
  The `early` report speaks against that: the `mchirp` error on held-out samples fell in three of four models (t = −2.24, −4.92, −8.73), so the fault is in the direction score (**inferred**), and the paper now says so.
- **m3: fixed.** True ψ is wrapped to [0, π) in both histogram scripts, and `histogram_throwaway_polarization_angle` is regenerated.
  The timestamped `analysis_output/` histograms stay as they were.
  The same flaw in `true_label_distributions` (δ, ι, ψ) is fixed and the figure regenerated.
- **m4: fixed in code.** Both bootstrap scripts now use (k+1)/(B+1); no verdict changes (**verified**).
  Existing reports keep their printed values, so 0.0000 there means p ≤ 0.0001.
  The rose and sky histograms use 2,000 samples; no paper figure or number depends on them.
  `snr_stratification_sky_position.py` prints NULL for effects below the floor; the paper and chapter wording "sub-floor" is the correct reading.
- **m5: disclosed.** The 0.10 rad floor is 6 % of chance for period 2π and 13 % for ψ; stated in the paper (§4.6).
  Nothing depends on it, since the individual-angle error is exactly chance.
- **m6: `plot_run.py` fixed.**
  The duplicated endpoint in `curriculum.py` is left as the record: `curriculum_dip_check.py` documents that grid, and training uses the analytic sin²ι (`tf_w_iota`).
  The chapter's citation mismatches are left for the chapter mirror.
- **m7: addressed** with a dated notice at the top of `closing_summary.md`.

Paper, same change:
- Title is now "Recovering Coalescence Phase and Polarization Angle from Gravitational-Wave Strain" (author asked for a shorter one without the null-result claim).
- The research question names the combinations, and no longer asks whether the degeneracy is "effectively exact".
- The §4.1 paragraph that defended the null with the face-on skew is replaced: it relied on the individual angles, which are at chance at any inclination.
  Networks and achievable error are both evaluated on validation events of the same dataset, so their comparison does not depend on the skew.

## Number trace and critical read-through of the paper (2026-12-25 18:39 +05:00)

- **Trace (verified):** `scripts/trace_paper_numbers.py`, report `paper_trace_output/paper_trace_20261226_022214.md`: 149 numbers (138 at the first run) in the prose, each tied to a result file or listed as a definition; no open problem.
  Control: a corrupted abstract number is caught.
  Bare integers (run counts, epochs) are not covered by the script and were checked by eye against the reports.
  Rerun it after every edit; it fails on any number that is not in its map.
- **Errors found and corrected in the paper:**
  - The p ≤ 0.0042 quoted for the cos ι correlation belongs to the permutation test on the cos ι error; the sentence now says that.
  - The highest validation loss of the noisy `cnn_attention` runs is 1.02, not 1.01.
  - A head collapsed at 111° reads a std_ratio of 0.91, not 0.92.
  - The machinery was called "verifiably healthy" and the loss wiring "confirmed correct", in a paper that reports the inverted assignment; both passages now say what the checks covered and that they missed it.
- **Achievable error, definition made explicit (§3.3).**
  The estimate is the direction of the posterior mean, which is optimal for the circular loss and not strictly for the angular MAE, so 0.890 is an upper limit on the smallest possible MAE.
  This can only strengthen the conclusion that the networks miss available information (**inferred**).
  The scored combination is selected by the true sign of cos ι, for the bound and the networks alike (**verified**, `ceiling_posterior.py`, `retrain_evaluate.py`); the paper now states it.
- **Appendix:** the sentence "not yet been through independent adversarial review" is removed, since the paper goes to a journal; the review gap stays open in `experiment_index.md`.
- **Still open for the paper:** no figure shows the main result (planned after the `tcn` runs are scored); the code-availability statement names no address; journal rules unknown (author asks the supervisor on 2026-12-26).

## The paper stands alone (2026-12-25 19:38 +05:00)

- **Decision (author):** the paper presents its own study and does not refer to the original `phic_psi_poc` investigation or call itself a redo.
  The first campaign, its inverted assignment and the corrected retrain belong to this study and stay.
- Wording changed in §§1–4, 6, 7 and the appendix ("original", "corrected combination", "earlier investigation", "Round-1", "new finding"); 18 commented-out lines removed from the sources.
- One disclosure is kept in neutral words: the four analysed runs were "chosen with the help of preliminary experiments and confirmed on positive-control R² alone", because the choice did carry over (entry "Down-select re-validation").
- Left for the release package: the file name `redo_models_train_val_loss` in the appendix.
- **Release plan under discussion, nothing done yet:** a standalone Zenodo package without git history, then arXiv, then the journal; no history rewrite of this repository.

## Figures of the paper (2026-12-25 19:56 +05:00)

- `paper_figures.py` draws every figure except the sweep from pinned result files; report `paper_figures_output/paper_figures_20261226_010723.md`.
  The mean errors (first campaign and fresh noise) and the chirp-mass R² recomputed from the plotted points match the result files to 1e-3 (**verified**).
- In the paper: chirp-mass control (redrawn, now a small vector file), truth against prediction for the four first-campaign runs, the collapsed head that passes the gate, training curves with fixed and fresh noise, and truth against estimate with the error distribution for the fresh-noise `cnn_attention` runs.
  Reason for the scatter plots (author): a good MAE can come from a poor scatter plot.
  `fig_results` repeats the numbers of the retrain table and is not in the paper.
- **Correction:** the λ = 0.10 false PASS (`poc_b`, φc) was called a two-point mode collapse in earlier entries and in the paper.
  It is one constant output: 299.6° for all 5,000 validation events, spread 0.16°; the scatter plot showed the same angle twice because of unwrapping (**verified**, `collapse_output/collapse_20261225_195128.md`, control chirp mass R² = 0.958).
  A constant output at this angle and norm reads a std_ratio of 0.929, against 0.930 measured; the earlier explanation in the paper used the wrong angle (111°).
  The gate verdict does not change.
- The `geometry` package overrode the IEEE page margins; without it the paper has 14 pages instead of 19, with the same text (**verified**, build without undefined references).
- **To redo when the `tcn` fresh-noise runs are scored:** re-pin `RETRAIN_FRESH_CSV`, rerun `paper_figures.py`, the sync and the trace.
- **Open:** the thesis chapter still has the two-point wording (chapter mirror not done yet).

## Outcome of the `tcn` fresh-noise runs (2026-12-25 22:36 +05:00)

Sources: `retrain_output/retrain_eval_fresh_final_20261225_223130.md` (primary, final epoch), `retrain_eval_fresh_20261225_223347.md` (lowest total loss, same verdicts), `retrain_eval_fresh_trajectories_20261225_223606.md`.
All nine runs reached epoch 200 (**verified**, `queue.log` and `history.csv`).

- **M and R: null in 3/3 seeds each** (**verified**; M 1.590 / 1.569 / 1.584 rad, R 1.560 / 1.560 / 1.561 rad, smallest p = 0.68).
  The stop rule (M or R recovered) is not triggered, and the agreed main claim stands.
- **H, the control: 1/3 passes the numeric rule, 2/3 at chance** (1.575 / 1.385 / 1.584 rad).
  By the fixed rules the `tcn` nulls are therefore not informative about the combination; the claim rests on `cnn_attention`.
- **The passing seed (202) hardly tracks the angle** (**verified** by an inline check on `retrain_predictions_fresh_final_20261225_223130.npz`; put it in a script before quoting it in the paper).
  Its answers form two groups, near 0.8 and near 4.2 rad, with 42% of all events in one 5° bin.
  Giving only the mean of each group scores 1.402 rad against 1.385 rad for the real predictions, and within a group the network does not beat the best constant.
  It separates two halves of the circle weakly.
  The same check on `cnn_attention` seed 101 gives 1.233 rad for two answers against 0.972 rad.
- That seed's loss leaves chance only after about epoch 160 and is still low-going at the end, so longer training might take it further (**inferred** from the curve).
- The flat bands in the M and R scatter plots are nearly constant outputs of the two heads; two or more bands appear because the scored head changes with the sign of cos ι (**inferred**).
- No further training, as agreed.
- **Pending:** paper text (`% PENDING` comment, abstract, discussion, conclusion, appendix), table source, figure and trace sources; to be done after the author has seen this result.

## `tcn` fresh-noise outcome written into the paper (2026-12-26 01:08 +05:00)

- Changed: abstract, introduction (third answer), §8.3 (new paragraphs and figure), retrain table, discussion, limitations, methodological lessons, conclusion, appendix.
  The claim that phase reading is not the obstacle is limited to `cnn_attention`; the `tcn` null is stated as uninformative.
- `two_answer_check.py` replaces the inline check of the previous entry: report `two_answer_output/two_answer_20261226_010643.md`, control PASS (**verified**).
  With a two-means split, `tcn` seed 202 scores 1.406 rad with two answers against 1.385 rad; `cnn_attention` loses at least 0.21 rad.
  The 1.402 rad of the previous entry came from a fixed split of the circle.
- New figure `fig_tcn_control`; the author asked for scatter plots beside every error result.
- Trace: `paper_trace_20261226_022214.md`, 149 numbers, no open problem. Paper builds at 14 pages without undefined references or overfull lines (**verified**).
- The appendix table is set at a readable size, and the page break before the references is gone.
- **Open:** thesis chapter mirror; code-availability wording and journal rules (author).

## Generator, waveform model and PyCBC cited in the paper (2026-12-26 02:22 +05:00)

- Added to §4.1: the dataset's signals and noise come from the generator of Zelenka, Brügmann and Ohme (their MLGWSC-1 entry; authorship from the `ml-gw-search` README), built on PyCBC, with each signal rescaled to a chosen SNR (**verified** in `re_package_hdf.py`).
- New references: Schäfer et al. 2023, Husa et al. 2016, Khan et al. 2016 (**verified** against the DOI records), Zelenka's PhD thesis 2023 (from the README of the generator), PyCBC (Zenodo concept DOI 10.5281/zenodo.596388, all versions).
- The PyCBC version that made the dataset is **unknown**, so no version is cited.
- `paper_summary.md` no longer calls the gate failure a two-point collapse.

## Thesis chapter brought in line with the paper (2026-12-26 06:05 +05:00)

- The chapter still concluded that the combination cannot be recovered, and had nothing on the achievable error, the retrain or the fresh-noise runs, so it was rewritten and not patched.
  It now follows the paper's text section by section, stands alone, and carries the same main claim and limits.
- Kept from the old chapter where still correct: SNR and edge-on tables, the full gate table, label, loss and uncertainty-weight figures, the optimizer-step check, and the limits of the `poc_b` and inclination heads.
- Dropped: the old sweep figure (it shows the inverted assignment), the wording on "convergent lines of evidence", the two-point collapse, and the future-work items since answered (ridge check by `combo_bootstrap.py`, sensitivity floor by the achievable-error calculation).
  The synthetic-data ablation is no longer listed either, as in the paper; the noise-free runs cover part of it, not all.
- The `.md` is now generated from the `.tex` by `scripts/chapter_tex_to_md.py`, so the two cannot drift apart.
  The chapter's hand-typed result tables are gone; `make_tables.py` writes them, and the paper's tables are unchanged by this (**verified**, `make_tables.py --check` and `sync_paper_assets.py --check`).
- **Verified:** chapter number trace PASS, 160 numbers, no problems; paper trace still 149, no problems; test build in a plain `report` wrapper, 29 pages, no undefined references.
- `thesis/references.bib` is a copy of the paper's file.
- **Open:** fit to the thesis template (small tables are stretched to the text width there); no adversarial review.

## Paper checked for back-references to the original experiment (2026-12-26 16:00 +05:00)

- No sentence calls the paper a redo or names the original experiment (**verified**, full read and keyword search at paper commit `8b4fca1`).
- Two places visible in the PDF still point to it: the file name `redo_models_train_val_loss` in the appendix, and "preliminary experiments" in the methods.
- The full list with suggested wording is in `paper_backreference_check.md`.
- **Open:** the author checks the list; the paper and the chapter are unchanged until then.

## Back-references removed from the paper and the chapter (2026-12-26 16:02 +05:00)

- Applied the list in `paper_backreference_check.md` (paper commit `f934f7f`); "preliminary experiments" in the methods is kept by the author's decision, because it discloses how the four runs were chosen.
- `redo_models_train_val_loss` is now `four_models_train_val_loss`; its title also said "(Redo)", so the figure was redrawn from the same histories.
- The limitation on "waveform-provenance and inclination-prior gaps" now names both gaps.
- The comment on top of the generated tables no longer names this directory, and the old paper title is gone from `references.bib`.
- **Verified:** number traces PASS (paper 149, chapter 160, no problems), table and sync checks ok, both test builds succeed, and neither PDF contains the word "redo".
- **Open:** the directory name `phic_psi_poc-redo`, to settle with the release package.

## Phase claim softened in the paper and the chapter (2026-12-26 12:52 +05:00)

- The paper said that `cnn_attention` reads the signal's phase and does not turn it into the combination, and that phase reading is therefore not the obstacle.
  The phase control and the combination were learned in separate runs, so this was too strong.
- The text now says that the network can learn the phase when trained on it directly, and that the runs trained on the combination were not tested for it.
  Whether they read the phase internally is **unknown**.
- Changed: abstract, introduction, fresh-noise section, discussion, threats to validity and conclusion, with the same wording in the chapter; no number changed.
  The main claim stands.
- This corrects the reading in the entries of 2026-12-25 14:46 and 2026-12-26 01:08 +05:00.
- The "What's still open?" list of `experiment_index.md` is brought up to date; settled items are under its "History".
