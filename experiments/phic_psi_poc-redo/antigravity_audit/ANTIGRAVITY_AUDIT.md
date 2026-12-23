# Independent Audit of `phic_psi_poc-redo`

**Audit date**: 2026-12-21  
**Target workspace**: `experiments/phic_psi_poc-redo/`  
**Scope**: All documentation, thesis/paper summaries, YAML configurations, training/evaluation/diagnostic scripts, logs, CSVs, saved prediction archives (`.npz`), generated LaTeX tables, and rendered figures present inside `experiments/phic_psi_poc-redo/`.

---

## 1. Scope, Methodology, and Visibility Boundaries

This audit was conducted independently from first principles by:
1. Reading all experiment documentation (`closing_summary.md`, `paper_summary.md`, `NOTES.md`, `UNDERSTANDING.md`, `formulae_reference.md`, `redo_procedure.md`, `preregistration_lam_retune.md`, `original_vs_redo_comparison.md`, `review_inheritance_map.md`, `qvalue_carryover.md`, `deep_comparison_task.md`, `experiment_index.md`, `run_commands.md`, `comments.md`, and `thesis/chapter_phic_psi_degeneracy.{md,tex}`).
2. Inspecting every Python script, YAML configuration, output report, CSV, and generated LaTeX table in the directory.
3. Executing `validation_script.py` (29/29 tests passing), inspecting the saved `.npz` prediction arrays (`analysis_output/scalar_predictions_20261019_125442.npz`, `histogram_throwaway_output/predictions_polarization_angle.npz`), visually inspecting the generated figures (`diagnostic_output/`, `analysis_output/`, `inclination_output/`, `rose_plot_output/`, `sky_mollweide_output/`, `sweep_1_1_ratio_vs_iota.png`), and running independent numerical checks on `curriculum.py` and `prereq_checks.py`.

**Boundary note (external files not mounted in this workspace):**
The dataset (`combined_repackaged.hdf`), training run directories (`runs/*/`), shared library (`src/gwml/`), original experiment (`experiments/phic_psi_poc/`), sibling paper repository (`../gw_research_paper/`), and `pycbc`/`tensorflow` runtime packages were outside the accessible workspace. Consequently, this audit did not re-run GPU model inference or inspect `runs/*/history.csv` and `runs/*/scatter/*.png` directly; all findings below are grounded in code, mathematics, and artifacts directly observed inside `experiments/phic_psi_poc-redo/`.

---

## 2. Executive Verdict

The experiment displays unusually thorough self-documentation, transparent reporting of failed gates and errata, and genuine engineering discipline in several areas (such as fixing the buggy `analyse_predictions.py` sky-separation metric, diagnosing the condition-number unit artifact in `curriculum_dip_check.py`, and parking `perturbation_trace_standalone.py` when its positive control failed).

However, **an independent first-principles audit reveals three critical methodological/mathematical defects and several major design gaps that were missed across all prior internal reviews and addenda**:

1. **Step 1.1 (`prereq_checks.py`) is mathematically broken and inverted `combo_A` vs. `combo_B`**, fabricating the `1.62–1.65×` face-on ratio in Figure 3.1 (`sweep_1_1_ratio_vs_iota.png`) from a duplicated-endpoint bug (`np.linspace(0, 2π, 100)`) and a scale-invariant linear Pearson correlation (`np.corrcoef`) on a wrapped angle vs. a $10^{-7}$ residual ripple. Because of this bug, `config_poc.yaml` (and both $\lambda$-retunes) set `well_constrained_combo: combo_B`, causing `SumDiffTrainer` to give full weight to the **degenerate** combination and suppress the **well-constrained** combination to zero at face-on (relative to `curriculum.py`'s own toy model). Furthermore, `curriculum.py`'s toy antenna pattern uses the opposite handedness from standard LAL/PyCBC conventions without ever testing the actual `PyCBC` generator.
2. **Exact 4-fold waveform symmetry makes all 6 baseline-mode runs mathematically incapable of learning individual $\varphi_c$ or $\psi$ at *any* inclination or *any* SNR.** For dominant-$(2,2)$-mode waveforms (`IMRPhenomD`), both $\varphi_c \mapsto \varphi_c + \pi$ and $(\varphi_c, \psi) \mapsto (\varphi_c + \pi/2, \psi + \pi/2)$ leave the strain identically invariant for all $\iota \in [0,\pi]$ and $\text{SNR} \to \infty$. Thus, individual regression targets in baseline mode (`poc_a`, `tcn`, `cnn_attention`, `cnn_baseline`, `inception_time`, `resnet1d`) have Bayes-optimal target $(0,0)$ everywhere. The *only* symmetry-invariant parameterization (`mode: poc`) was tested exclusively on the non-converging `tcn` trunk (`poc_b`) and was **never tested on `cnn_attention`**—the sole trunk that passed the `std_ratio` gate, showed phase-sensitive training capacity, and extracted real sky-position signal—nor was `poc_b` ever evaluated directly on `combo_A`/`combo_B` in Stage 2b(i).
3. **Seven documents (including `closing_summary.md`, `paper_summary.md`, `original_vs_redo_comparison.md`, and `thesis/chapter_phic_psi_degeneracy.{md,tex}`) propagate a false claim about `poc_b`'s bootstrap evaluation.** They assert as "verified" that `bootstrap_ang_mae.py`'s `transforms.inverse(raw_pred)` call uses ground-truth-assisted branch disambiguation (`formulae_reference.md` §A.8). In reality, `reconstruct_phic_psi` and `pick_nearest_candidate` are never called anywhere outside `validation_script.py`, and `transforms.inverse(raw_pred)` takes no ground-truth input.

Because of **(1)** and **(2)**, while the evidence solidly establishes that **the tested baseline regression models and the `tcn` PoC model (`poc_b`) fail to recover $\varphi_c$, $\psi$, or $2\varphi_c \pm 2\psi$**, the stronger claim that *point regression cannot recover $2\varphi_c \pm 2\psi$ from strain* is **not yet established**.

---

## 3. Critical Findings

### C1. `prereq_checks.py` Step 1.1 Is Mathematically Invalid, Inverted `combo_A`/`combo_B`, and Fabricated the `1.62×` Face-On Ratio

**Location:** [`prereq_checks.py`](../prereq_checks.py#L87-L187), [`curriculum.py`](../curriculum.py#L39-L88), [`config_poc.yaml`](../config_poc.yaml#L52-L53), [`trainer.py`](../trainer.py#L474-L497), [`sweep_1_1_ratio_vs_iota.png`](../sweep_1_1_ratio_vs_iota.png).

#### 1. What `curriculum.py`'s toy model actually predicts
In [`curriculum.py`](../curriculum.py#L39-L88):
$$h_+ = k_1(\iota)\cos(2\Phi + 2\varphi_c), \qquad h_\times = k_2(\iota)\sin(2\Phi + 2\varphi_c)$$
$$F_+ = a\cos(2\psi) + b\sin(2\psi), \qquad F_\times = b\cos(2\psi) - a\sin(2\psi)$$
where $k_1(\iota) = \frac{1+\cos^2\iota}{2}$ and $k_2(\iota) = \cos\iota$.

At face-on $\iota = 0$ ($\cos\iota = +1 > 0$, so $k_1 = k_2 = 1$):
$$\text{detector\_signal} = F_+ h_+ + F_\times h_\times = a\cos\!\bigl(2\Phi + 2\varphi_c + 2\psi\bigr) + b\sin\!\bigl(2\Phi + 2\varphi_c + 2\psi\bigr).$$
Therefore, for $\cos\iota > 0$, the signal depends **exclusively** on **`combo_A` $= 2\varphi_c + 2\psi$** and has **zero** dependence on `combo_B` $= 2\varphi_c - 2\psi$. (Indeed, `prereq_checks.py`'s own harness self-check at lines 90–117 holds `2φc + 2ψ = const` at $\iota = 0$ and verifies that $(R, \delta)$ stays constant to $10^{-14}$, and [`formulae_reference.md`](../formulae_reference.md#L96) confirms the same identity.) At $\iota = \pi$ ($\cos\iota = -1 < 0$), $k_2 = -1$ flips the sign, making **`combo_B` $= 2\varphi_c - 2\psi$** the well-constrained combination.

Direct numerical check on `curriculum.py` at $\iota = 0.05$ ($\cos\iota > 0$, $a=0.6, b=0.8$, `endpoint=False`):
- Varying `combo_A` over $[0, 2\pi)$ with `combo_B` fixed: $\text{std}(\sin\delta) = 0.7071$, $\text{std}(\cos\delta) = 0.7071$ (full unit-circle phase variation).
- Varying `combo_B` over $[0, 2\pi)$ with `combo_A` fixed: $\text{std}(\sin\delta) = 2.69 \times 10^{-7}$, $\text{std}(\cos\delta) = 6.23 \times 10^{-8}$ (essentially zero variation, $10^7\times$ smaller).

#### 2. Why `prereq_checks.py` produced the exact opposite result (`combo_B` for $\cos\iota > 0$)
In [`prereq_checks.py`](../prereq_checks.py#L152-L186), Step 1.1 sweeps `cA_vals = np.linspace(0, 6*pi, 50)` (and `cB_vals` identically) and scores sensitivity by:
```python
cA_corr_R.append(np.abs(np.corrcoef(cA_vals, R_vals)[0, 1]))
cA_corr_delta.append(np.abs(np.corrcoef(cA_vals, delta_vals)[0, 1]))
```
This fails for three compounding mathematical reasons:
1. **Scale invariance of Pearson `corrcoef`:** Dividing by `std(delta_vals)` and `std(R_vals)` erases signal amplitude completely. At $\iota = 0.05$, sweeping `combo_B` changes $\delta$ by only $\text{std}(\delta) = 2.71 \times 10^{-7}\text{ rad}$, while sweeping `combo_A` changes $\delta$ across $[-\pi, \pi]$ ($\text{std}(\delta) = 1.802\text{ rad}$), yet `np.corrcoef` treats both variations on equal footing.
2. **Linear correlation on a wrapped `atan2` angle over $3\times 2\pi$:** As `cA_vals` increases over $[0, 6\pi]$, `delta` wraps across $\pm\pi$ three times as a sawtooth (`corr = 0.094`), whereas when sweeping `cB_vals`, `delta` stays inside a tiny $10^{-7}$ unwrapped sinusoid (`corr = 0.162`). Thus, the *degenerate* combination artificially scores a higher linear correlation than the *true physical observable*.
3. **Duplicated orbital-phase endpoint (`Phi = np.linspace(0, 2*pi, 100)` at line 88):** This is the exact same endpoint bug later discovered in `curriculum.py` by [`curriculum_dip_check.py`](../curriculum_dip_check.py), which [`NOTES.md`](../NOTES.md#L583) explicitly flagged as *"Whether `prereq_checks.py` shares the duplicated-endpoint grid; not checked."* It **does** share it. Because $0$ and $2\pi$ are sampled twice, `project_to_R_delta` acquires a spurious $\sim 1\%$ non-orthogonality error in $R$ (`std(R) = 0.35` out of `50.4`) that oscillates with `combo_A`, suppressing `cA_corr_R` from `0.1595` to `0.0812` at $\iota = 0.05$.

When the duplicated endpoint is fixed (`endpoint=False`, keeping `prereq_checks.py`'s otherwise unchanged `corrcoef` logic over 200 sky draws):
- At $\iota = 0.050$ (face-on): `mA = 0.2777`, `mB = 0.3132`, **ratio $= 1.128\times$** (not `1.62×`!).
- At $\iota = 0.785$ ($\pi/4$): `mA = 0.2718`, `mB = 0.3150`, **ratio $= 1.159\times$**.
- At $\iota = 1.550$ (edge-on): `mA = 0.2618`, `mB = 0.2888`, **ratio $= 1.103\times$**.

Thus, **both the `1.62–1.65×` face-on peak and the downward-sloping profile of Figure 3.1 (`sweep_1_1_ratio_vs_iota.png`), as well as the `well_constrained_combo: combo_B` decision**, are numerical artifacts of `prereq_checks.py`'s broken correlation formula and duplicated phase endpoint.

#### 3. Downstream impact on training and unverified PyCBC handedness
- Because `config_poc.yaml`, `config_lam005_retune_b.yaml`, and `config_lam010_retune_b.yaml` all set `well_constrained_combo: combo_B` and `sign_dependent_combo: true`, [`trainer.py`](../trainer.py#L485-L488) applied weight $1.0$ to `combo_B` when $\cos\iota \ge 0$ and weight $w(\iota) = 1 - \cos^2\iota$ to `combo_A`—**suppressing the toy model's only well-constrained combination toward zero near face-on while training at full weight on the unconstrained combination**.
- Moreover, [`formulae_reference.md`](../formulae_reference.md#L98) and [`comments.md`](../comments.md#L15) explicitly note that `curriculum.py`'s $F_+ / F_\times$ transforms with opposite handedness ($e^{+2i\psi}$ vs. $e^{-2i\psi}$) relative to standard conventions (such as LALSuite's `LALComputeDetAMResponse`), dismissing this as *"Nothing to fix"* because the $\iota = 0$ invariance check still passes. That dismissal is incorrect: reversing $\psi$'s handedness swaps $2\varphi_c + 2\psi$ and $2\varphi_c - 2\psi$. Crucially, Step 1.1 was **never tested against the actual `PyCBC` `IMRPhenomD` + `Detector.antenna_pattern` generator** used to create `combined_repackaged.hdf`, so the true sign alignment between `curriculum.py`, `prereq_checks.py`, and the dataset remains unverified (and at best could only match `config_poc.yaml` by a double-negation coincidence between a flipped toy $F_\times$ and a flipped `corrcoef` bug).

---

### C2. Exact 4-Fold Waveform Symmetry Makes All 6 Baseline-Mode Runs Mathematically Incapable of Recovering Individual $\varphi_c$ or $\psi$ Anywhere; `mode: poc` Was Never Tested on `cnn_attention`

**Location:** [`redo_procedure.md`](../redo_procedure.md#L28), [`trainer.py`](../trainer.py#L401-L436), [`config_baseline.yaml`](../config_baseline.yaml), [`config_tcn.yaml`](../config_tcn.yaml), [`config_cnn_attention.yaml`](../config_cnn_attention.yaml), [`diagnostic_output/combo_loss_trajectories.png`](../diagnostic_output/combo_loss_trajectories.png).

#### 1. Exact symmetry at all inclinations and all SNRs
For a non-precessing dominant-$(2,2)$-mode waveform (`IMRPhenomD`), $h_+$ and $h_\times$ depend on $2\varphi_c$, and $F_+, F_\times$ depend on $2\psi$. Consequently, for **every inclination $\iota \in [0, \pi]$** (face-on, mixed, and edge-on alike), **every sky position**, **any number of detectors**, and **arbitrarily high SNR ($\text{SNR} \to \infty$)**:
1. Shifting $\varphi_c \mapsto \varphi_c + \pi$ (with $\psi$ fixed) shifts $2\varphi_c \mapsto 2\varphi_c + 2\pi$, leaving $h_+$ and $h_\times$ identically unchanged. Thus `coa_phase` has physical period $\pi$, not $2\pi$. Keeping `period = 2π` in `heads_spec.py` (justified in [`redo_procedure.md`](../redo_procedure.md#L28) because the raw label spans $[0, 2\pi)$—even though `polarization_angle` also spans $[0, 2\pi)$ in `combined_repackaged.hdf` and was given `period = π`!) guarantees that the two antipodal vectors $(\sin\varphi_c, \cos\varphi_c)$ and $(\sin(\varphi_c+\pi), \cos(\varphi_c+\pi)) = -(\sin\varphi_c, \cos\varphi_c)$ correspond to identical waveforms.
2. Shifting $(\varphi_c, \psi) \mapsto (\varphi_c + \frac{\pi}{2}, \psi + \frac{\pi}{2})$ simultaneously shifts $2\varphi_c \mapsto 2\varphi_c + \pi$ (negating both $h_+$ and $h_\times$) and $2\psi \mapsto 2\psi + \pi$ (negating both $F_+$ and $F_\times$), leaving $h(t) = F_+ h_+ + F_\times h_\times$ **identically unchanged** while negating $(\sin 2\varphi_c, \cos 2\varphi_c)$ and $(\sin 2\psi, \cos 2\psi)$.

Therefore, for **every** waveform in the dataset, the conditional expectations under the true likelihood satisfy:
$$\mathbb{E}\!\left[(\sin\varphi_c, \cos\varphi_c) \mid h_{\text{clean}}(t)\right] = (0, 0), \qquad \mathbb{E}\!\left[(\sin 2\psi, \cos 2\psi) \mid h_{\text{clean}}(t)\right] = (0, 0).$$
**No deterministic regression function of strain can ever generalize on individual `coa_phase` or `polarization_angle` in baseline mode**, even at edge-on and infinite SNR—not because of face-on degeneracy, but because of an exact discrete 4-fold symmetry across the entire parameter space. The only way a baseline-mode network can reduce training circular loss below `1.0` (as seen in [`combo_loss_trajectories.png`](../diagnostic_output/combo_loss_trajectories.png) for `cnn_baseline` $\to 0.25/0.40$, `cnn_attention` $\to 0.54/0.56$, `inception_time` $\to 0.67/0.70$, and `resnet1d` $\to 0.66$) is by memorizing the unique per-event noise realization.

#### 2. Consequence for experimental coverage
Because baseline mode is mathematically doomed on individual $\varphi_c$ and $\psi$, the **only** formulation in this experiment that is invariant under the 4-fold symmetry—and therefore capable in principle of testing whether phase/polarization information is recoverable by regression—is **`mode: poc`** (`combo_A = 2φc + 2ψ` and `combo_B = 2φc - 2ψ`).

Yet:
- **`mode: poc` was tested on only one trunk (`tcn`, `poc_b`)**, which failed to fit even the training split (`circular_loss_combo_A/B = 0.985–0.987`), collapsed to constant outputs (`polarization_angle` `circ_r = 1.000`, `coa_phase` `circ_r = 0.971`), and received a potentially inverted curriculum assignment (Finding C1).
- **`cnn_attention` was never tested in `mode: poc`**, even though `cnn_attention` is the **only** carried-forward trunk that: (a) cleanly passed the Step 0 `std_ratio` gate (`0` of `80` epochs outside `[0.5, 2.0]` on both heads in [`diagnostic_gate_all_models_20261130_104835.md`](../diagnostic_output/diagnostic_gate_all_models_20261130_104835.md)), (b) demonstrated capacity to extract phase-relevant features on the training set, and (c) demonstrated genuine generalizing cross-detector antenna-pattern sensitivity on `sky_position` (`+12.58°`, `+23.23σ`, SNR-monotonic).
- **Stage 2b(i) never evaluated `poc_b` on `combo_A` or `combo_B`:** Contrary to [`preregistration_lam_retune.md`](../preregistration_lam_retune.md#L32-L34)—which explicitly warned against testing `poc_b`'s raw individual heads and mandated evaluating `combo_A` and `combo_B` directly—`bootstrap_ang_mae.py`, `snr_stratification.py`, `inclination_stratification.py`, and `analyse_predictions.py` all evaluated `poc_b`'s raw `coa_phase` and `polarization_angle` outputs instead of `combo_A` and `combo_B` (only epoch-level `val_circular_loss_combo_A/B = 0.9999/0.9895` in `history.csv` and an 8-sample Check 6 printout were checked for the combos).

---

### C3. False "Ground-Truth-Assisted Branch Reconstruction" Claim Propagated Across Seven Documents

**Location:** [`closing_summary.md`](../closing_summary.md#L41), [`original_vs_redo_comparison.md`](../original_vs_redo_comparison.md#L290-L295), [`deep_comparison_task.md`](../deep_comparison_task.md#L61), [`NOTES.md`](../NOTES.md#L234), [`paper_summary.md`](../paper_summary.md#L86), [`experiment_index.md`](../experiment_index.md#L60), [`thesis/chapter_phic_psi_degeneracy.md`](../thesis/chapter_phic_psi_degeneracy.md#L411), [`thesis/chapter_phic_psi_degeneracy.tex`](../thesis/chapter_phic_psi_degeneracy.tex#L580); vs. [`bootstrap_ang_mae.py`](../bootstrap_ang_mae.py#L216), [`transform_utils.py`](../transform_utils.py#L177-L325).

Multiple core documents—including the thesis chapter (§8.3, Threats to Validity, and the Claim-to-Artifact Appendix) and `paper_summary.md`—state as a **"confirmed directly in the code"** fact that `poc_b`'s individual `coa_phase`/`polarization_angle` bootstrap results in `bootstrap_ang_mae.py` rely on ground-truth-assisted branch disambiguation:
> *"`bootstrap_ang_mae.py`'s `transforms.inverse` call, for poc-mode models, routes through the branch-disambiguation machinery of `formulae_reference.md` §A.8, which by construction needs the true angle to select the correct branch among the naive eight reconstruction candidates."* ([`thesis/chapter_phic_psi_degeneracy.md`](../thesis/chapter_phic_psi_degeneracy.md#L411), [`original_vs_redo_comparison.md`](../original_vs_redo_comparison.md#L293))

**Verification against actual source code:**
1. A repository-wide `grep` for `reconstruct_phic_psi` and `pick_nearest_candidate` proves they are imported and called **only in [`validation_script.py`](../validation_script.py)**—nowhere in `bootstrap_ang_mae.py`, `analyse_predictions.py`, `inclination_stratification.py`, `snr_stratification.py`, `evaluate_poc.py`, or `trainer.py`.
2. In [`bootstrap_ang_mae.py`](../bootstrap_ang_mae.py#L215-L217):
   ```python
   raw_pred = trainer.predict(strain, batch_size=256, verbose=0)
   pred = transforms.inverse(raw_pred)
   true = transforms.physical_targets(params)
   ```
   `transforms.inverse(raw_pred)` is `TargetTransforms.inverse` from the shared `src/gwml/data/transforms.py` (which [`qvalue_carryover.md`](../qvalue_carryover.md#L11-L12) confirms is unmodified and contains none of the PoC math). It receives **only `raw_pred`**—it does not accept `params` or `true`—and decodes `raw_pred["coa_phase"]` and `raw_pred["polarization_angle"]` directly via `atan2(sin, cos)` (exactly as [`evaluate_poc.py`](../evaluate_poc.py#L78-L81) notes: *"for mode=poc, the individual coa_phase / polarization_angle heads are NOT trained directly... so their validation metrics above will show dead/frozen values"*).

This unverified narrative claim was copied from [`deep_comparison_task.md`](../deep_comparison_task.md#L61) into seven downstream documents without checking `TargetTransforms.inverse` or `reconstruct_phic_psi` call sites.

---

## 4. Major Findings

### M1. The Step 0 `std_ratio` Gate Is Fundamentally Invalid as a `|v|`-Health Test in Both Directions

**Location:** [`preregistration_lam_retune.md`](../preregistration_lam_retune.md#L20-L29), [`diagnostic_logvar_gate.py`](../diagnostic_logvar_gate.py#L141-L161), [`diagnostic_checks_20260916_113913.log`](../diagnostic_output/diagnostic_checks_20260916_113913.log#L321-L342), [`UNDERSTANDING.md`](../UNDERSTANDING.md#L130-L135).

The experiment's pre-registered Step 0 gate uses `std_ratio` $\in [0.5, 2.0]$ to test whether `|v|`-space (the raw vector norm $\|v_{\text{raw}}\|$) stabilized. As [`UNDERSTANDING.md`](../UNDERSTANDING.md#L130-L135) itself derived, because `StdRatio` pools the two vector components `(s, c)` into one 1D array, a head collapsed at a fixed angle $\theta_0$ with norm $r$ yields $\text{std\_ratio} = r|\sin(\theta_0 - \pi/4)|$.

What the documentation missed is that Check 6's forward-pass printout ([`diagnostic_checks_20260916_113913.log`](../diagnostic_output/diagnostic_checks_20260916_113913.log#L321-L342)) proves **the $\lambda = 0.01$ gate failure itself was driven by this angle-dependent formula, not by collapsed norms**:
- In `poc_b` ($\lambda=0.01$), the actual raw norms are healthy (`|z_phic_raw| = 0.74–0.82`, `|z_psi_raw| = 0.75–0.83`).
- Yet `poc_b` `polarization_angle` failed Step 0 with `val_std_ratio = 0.251` purely because $2\psi$ collapsed near $206.8^\circ$, where $0.80 \times |\sin(206.8^\circ - 45^\circ)| = 0.250$.
- Conversely, at $\lambda = 0.10$, `poc_b` `coa_phase` collapsed near $\sim 111^\circ$ ($|\sin(111^\circ - 45^\circ)| = 0.914$) and falsely passed with `0.930`.

Thus, `std_ratio` fails both as a norm-health check and as an angular-diversity check: a constant output with healthy norm passes if collapsed near $135^\circ$ or $315^\circ$ and fails if collapsed near $45^\circ$ or $225^\circ$. Direct norm monitoring (`mean(||v||)` and `std(||v||)`) was never logged.

---

### M2. `inclination` Conclusion Contradicts the Permutation Bootstrap and Omits $\cos\iota$ Evaluation

**Location:** [`bootstrap_ang_mae_20260916_113955.md`](../bootstrap_output/bootstrap_ang_mae_20260916_113955.md), [`inclination_stratification_20260923_132228.md`](../inclination_output/inclination_stratification_20260923_132228.md), [`inclination_scatter_20260923_132228.png`](../inclination_output/inclination_scatter_20260923_132228.png), [`UNDERSTANDING.md`](../UNDERSTANDING.md#L428-L441), [`thesis/chapter_phic_psi_degeneracy.md`](../thesis/chapter_phic_psi_degeneracy.md#L279-L301).

[`UNDERSTANDING.md`](../UNDERSTANDING.md#L428-L436) and [`thesis/chapter_phic_psi_degeneracy.md`](../thesis/chapter_phic_psi_degeneracy.md#L279-L289) conclude that `inclination` is *"partial mode collapse, not a small real signal... predictions cluster into a handful of preferred angles largely independent of the true value."*

**This interpretation is mathematically inconsistent with the bootstrap test:**
1. A label-permutation test conditions on the exact marginal distribution of the predictions. If predictions were independent of true $\iota$ (pure partial mode collapse), shuffling `true` labels would yield $\mathbb{E}[z] = 0$.
2. Instead, **all four models** achieve positive $z$-scores in [`bootstrap_ang_mae_20260916_113955.md`](../bootstrap_output/bootstrap_ang_mae_20260916_113955.md): `+2.00` ($p=0.0223$), `+2.58` ($p=0.0052$), `+2.58` ($p=0.0059$), and `+3.58` ($p=0.0003$ in `cnn_attention`, surviving the 12-test Bonferroni threshold $0.00417$; Fisher combined $\chi^2_8 = 44.61$, $p \approx 4\times 10^{-7}$).
3. In [`inclination_stratification_20260923_132228.md`](../inclination_output/inclination_stratification_20260923_132228.md), **all four models** show the exact monotonic ordering `face-on MAE < mixed MAE < edge-on MAE` (`1.524 < 1.554 < 1.567`, `1.491 < 1.553 < 1.583`, `1.521 < 1.540 < 1.556`, `1.497 < 1.527 < 1.559`)—the opposite of $\varphi_c/\psi$.
4. **Physical cause:** As [`NOTES.md`](../NOTES.md#L312) itself verified with `pycbc`, IMRPhenomD is invariant under $\iota \leftrightarrow 2\pi - \iota$, meaning $\sin\iota$ is unidentifiable while $\cos\iota$ *is* identifiable (and at $\iota = 0, \pi$, $\sin\iota = 0$ so the mirror ambiguity vanishes). Under Huber loss on $(\sin\iota, \cos\iota)$, the unidentifiable $\sin\iota$ component collapses/drifts (`circ_r = 0.32–0.60`, visible in [`inclination_scatter_20260923_132228.png`](../inclination_output/inclination_scatter_20260923_132228.png)), while weak recovery of $\cos\iota$ produces the statistically real sub-floor reduction in `ang_MAE` (most visibly near $\iota \approx 0, \pi$ in `cnn_attention`'s scatter). The authors reversed their reading simply because they visually checked raw $\iota$ for a diagonal without ever computing $R^2$ or correlation on $\cos\hat\iota$ vs. $\cos\iota$.

---

### M3. Curriculum-Weight / Homoscedastic-Weighting Coupling and Clamp Saturation

**Location:** [`trainer.py`](../trainer.py#L499-L506), [`diagnostic_output/logvar_trajectories.png`](../diagnostic_output/logvar_trajectories.png), [`diagnostic_output/logvar_gate_trajectories.png`](../diagnostic_output/logvar_gate_trajectories.png).

1. **Curriculum $\times$ Uncertainty-Weighting Cancellation:** In [`trainer.py`](../trainer.py#L499-L506), `loss_A_mean = tf.reduce_mean(w_A * loss_A_per_sample)` divides by batch size $N$ rather than $\sum w_A$. Because $\cos\iota$ is symmetric around $0$ and $\mathbb{E}[\sin^2\iota] = 0.5$ for $\iota \sim \text{Uniform}(0, 2\pi)$, $\mathbb{E}[w_A] = \mathbb{E}[w_B] = 0.5(1) + 0.5(0.5) = 0.75$. When `loss_A ≈ 1.0`, `loss_A_mean ≈ 0.75`, so the homoscedastic optimum $\exp(-s_A^*) = 1/\text{loss\_A\_mean} \approx 4/3 = 1.333$. This quantitatively explains the `~1.35` plateau of `weight_combo_A`/`weight_combo_B` in [`logvar_gate_trajectories.png`](../diagnostic_output/logvar_gate_trajectories.png)—confirming [`UNDERSTANDING.md`](../UNDERSTANDING.md#L88-L89) §2.3 and showing that homoscedastic weighting partially re-amplifies the average combo loss scale by $\approx 4/3$.
2. **Clamp ceiling saturation on positive controls:** In [`logvar_trajectories.png`](../diagnostic_output/logvar_trajectories.png), `mchirp`, `merger_time`, and `snr` all hit the upper clamp $e^3 \approx 20.09$ by epochs ~15–30 across the models, flattening relative weighting among the healthy heads.

---

### M4. Experimental Design & Control Gaps

1. **Single seed (`42`) with `deterministic_ops: false`:** Run-to-run GPU nondeterminism alone flips identical configurations (`config_baseline.yaml` vs. `config_tcn.yaml`, verified via programmatic YAML diff) from `COLLAPSE` (`0.966`) to `~` (`0.629`) on $\psi$ and `0.532` to `0.836` on $\varphi_c$, and shifts weak-head statistics across campaigns. Comparing single runs of different architectures or $\lambda$ values without multi-seed variance estimates is fragile.
2. **Missing positive-control calibration for fine carrier phase:** `mchirp`, `merger_time`, and `snr` measure chirp evolution, envelope peak timing, and integrated amplitude; `cnn_attention`'s `sky_position` skill likely reflects inter-detector amplitude/timing cues. Without a synthetic-target control (injecting a known-recoverable $2\varphi_c \pm 2\psi$ or $\cos\iota$-conditioned phase signal) or a high-SNR ($\text{SNR} = 25\text{–}30$) / Fisher-matrix check, the study cannot separate fundamental physical degeneracy from SNR-7–15 carrier-phase sensitivity limits or optimization failure.
3. **Unphysical $\iota \sim \text{Uniform}(0, 2\pi)$ prior:** Over-represents face-on systems ($28.7\%$ vs. $10\%$ isotropic) and under-represents edge-on systems ($32.7\%$ vs. $50\%$ isotropic), mildly biasing pooled metrics toward the face-on degeneracy limit (though band-stratified checks inspect edge-on separately).
4. **Uncontrolled config differences across the 7-run screen:** Programmatic diff of all `config_*.yaml` files confirms `cnn_attention` and `cnn_baseline` use `min_lr: 1.0e-7` vs. `1.0e-6` for the TCN/InceptionTime/ResNet configs, and `config_resnet1d.yaml` sets `warmup_epochs: 5` vs. `0` for all other configs (an unreported difference in §4.5's "Training protocol"). Also, `history.csv` omits the learning rate.
5. **Down-selection without numeric threshold:** 3 trunks (`cnn_baseline`, `inception_time`, `resnet1d`) were dropped qualitatively and never run through Stage 2b(i) or `mode: poc`, even though `cnn_baseline` showed the strongest training-set phase-fitting capacity (`0.25/0.40` circular loss in `combo_loss_trajectories.png`).

---

## 5. Moderate and Minor Findings

### m1. Stale Pre-Correction Formula Labels and Wrong Caption in Figures 5.2 and 5.3
**Location:** [`diagnostic_checks.py`](../diagnostic_checks.py#L464-L474), [`combo_loss_trajectories.png`](../diagnostic_output/combo_loss_trajectories.png), [`logvar_trajectories.png`](../diagnostic_output/logvar_trajectories.png), [`thesis/chapter_phic_psi_degeneracy.md`](../thesis/chapter_phic_psi_degeneracy.md#L195).
- `diagnostic_checks.py` defines its own `log_var_targets` dictionary with the **wrong pre-correction labels** `r"$\phi_c+2\psi$"` and `r"$\phi_c-2\psi$"` instead of importing `COMBO_LABELS` from [`combo_labels.py`](../combo_labels.py). Consequently, Figures 5.2 and 5.3 (`combo_loss_trajectories.{png,pdf}`, `logvar_trajectories.{png,pdf}`) still render $\phi_c \pm 2\psi$ in their legends.
- Additionally, the thesis chapter's Figure 5.2 caption says *"Combo/circular-loss trajectories for `poc_redo_b`, all 80 epochs"*, whereas the actual image is a 7-panel plot covering **all 7 Round-1 runs**.

### m2. `perturbation_trace_standalone.py` Calibration Failure Mechanism Undiagnosed
**Location:** [`perturbation_trace_standalone.py`](../perturbation_trace_standalone.py#L140-L213), [`perturbation_trace_early_20260916_114129.md`](../perturbation_trace_output/perturbation_trace_early_20260916_114129.md).
- `trace_model` applies **25 consecutive Adam steps (`lr=1e-3`) on the same single 128-sample batch** (including updating BatchNorm statistics in `training=True`) while measuring step-to-step displacement on a disjoint 512-sample probe. Single-batch overfitting/overshoot explains why `mchirp` fails `net_vs_sum > 0.4` (`0.068–0.296`, reading `AMBIGUOUS` despite `t = -4.92` and `-8.73`), while `cnn_attention`'s memorizing `coa_phase`/`polarization_angle` heads spuriously read `DIRECTIONAL (coherent drift)` (`net/sum = 0.432 / 0.622`). Parking `final` was appropriate, though the single-batch probing design itself is flawed.

### m3. Histogram Range Truncation for `polarization_angle` True Labels
**Location:** [`analyse_predictions.py`](../analyse_predictions.py#L597-L602), [`histogram_throwaway.py`](../histogram_throwaway.py#L92-L95), [`predictions_polarization_angle.npz`](../histogram_throwaway_output/predictions_polarization_angle.npz).
- Confirmed directly in `predictions_polarization_angle.npz`: `true` values span `[0.00064, 6.28015]` ($[0, 2\pi)$), while `pred` values span $[0, \pi)$. Both scripts call `ax.hist(true_vals, bins=40, range=(0, np.pi))`, silently discarding half of the true distribution on the plotted histogram (`angular_mae` is unaffected because `res_wrapped` wraps mod $\pi$).

### m4. Minor Statistical and Sample-Count Inconsistencies
- [`bootstrap_ang_mae.py`](../bootstrap_ang_mae.py#L149) and [`bootstrap_sky_separation.py`](../bootstrap_sky_separation.py#L104) report `p_value = np.mean(null <= obs)`, yielding `0.0000` for `0/10,000` exceedances instead of a `(k+1)/(B+1)` upper bound (`p < 1e-4`).
- [`rose_plot_residuals.py`](../rose_plot_residuals.py#L38) and [`sky_angular_separation_hist.py`](../sky_angular_separation_hist.py#L38) evaluate `N_SAMPLES = 2000` rather than `5000` (and [`sky_position_mollweide.py`](../sky_position_mollweide.py#L37) uses `500`), whereas all tabular/bootstrap analyses use `5000`.
- `sky_position` `poc_a`/`poc_b`/`tcn` results (`+2.86°–3.43°`, $z = +5.21\sigma\text{ to }+6.54\sigma$, flat across SNR terciles) are labeled `NULL` in [`snr_stratification_sky_position.py`](../snr_stratification_sky_position.py#L187) vs. `sub-floor` in [`tab_sky.tex`](../tables_output/generated/tab_sky.tex#L117-L119) and `small-but-real, sub-floor` in [`thesis/chapter_phic_psi_degeneracy.tex`](../thesis/chapter_phic_psi_degeneracy.tex#L449-L451).

### m5. Unnormalized Materiality Floor Across Different Periodic Domains
- The `0.10 rad` materiality floor corresponds to `6.4%` of the null MAE for `coa_phase` ($\pi/2$) and `sky_position` ($90^\circ$), but `12.7%` of the null MAE for `polarization_angle` ($\pi/4$), applying twice the relative threshold to $\psi$.

### m6. Minor Code, LaTeX, and Citation Discrepancies
- [`scripts/plot_run.py`](../scripts/plot_run.py#L48-L51) raises `UnboundLocalError` if `'experiment'` is not in `str(ROOT_)`.
- [`curriculum.py`](../curriculum.py#L152) still contains the duplicated-endpoint `np.linspace(0, 2*np.pi, n_Phi)` grid documented in `UNDERSTANDING.md` §3.9.
- [`thesis/chapter_phic_psi_degeneracy.tex`](../thesis/chapter_phic_psi_degeneracy.tex#L419) cites `inclination_stratification_20260916_113601.md` in Table 6.7's caption while its Appendix (line 661) cites `20260923_132228.md`; its `\usepackage` lines precede `\chapter` as a fragment; and `tab:phicpsi:redo:sky` differs in wording from `tables_output/generated/tab_sky.tex`.

### m7. Superseded Claims in `closing_summary.md` Main Body
- Per the repo's snapshot-with-addenda convention, [`closing_summary.md`](../closing_summary.md) retains outdated main-body claims (e.g., all 4 methods run on all 4 models; `inclination` showing a diagonal trend), corrected only in the bottom addenda (2026-10-19, 2026-12-07, 2026-12-13). External readers starting at the top of `closing_summary.md` can easily be misled unless they read through all addenda.

---

## 6. Elements Verified as Sound

To preserve balance, the following components were independently verified and found to be sound:
- **Vector algebra & reconstruction math ([`transform_utils.py`](../transform_utils.py), [`validation_script.py`](../validation_script.py)):** `complex_mul`, `complex_mul_conj`, `double_angle`, `circular_loss`, and brute-force 8-candidate `reconstruct_phic_psi` are algebraically exact; 29/29 checks in `validation_script.py` pass locally.
- **Circular loss and baseline metrics ([`trainer.py`](../trainer.py), [`analyse_predictions.py`](../analyse_predictions.py)):** `1 - dot(u_pred, u_true)` is isotropic and correctly implemented in `_baseline_total_loss`, `_poc_total_loss`, and `CircularMetric`. The `2026-10-19` fix to `analyse_predictions.py`'s sky-position calculation (`radec_to_unit_vector` + `angular_separation`) and 5,000-sample rerun agree with `bootstrap_sky_separation_20260918_151359.md` and `tables_output/generated/tab_*.tex` to reported precision.
- **Label uniformity ([`true_label_stats.csv`](../diagnostic_output/true_label_stats.csv)):** True `coa_phase`, `polarization_angle`, and `inclination` are verified uniform (`circular_r ≤ 0.0128`, `max_bin_frac ≤ 0.0586` vs. `0.05` expected).
- **`cnn_attention` sky-localization finding ([`bootstrap_sky_separation_20260918_151359.md`](../bootstrap_output/bootstrap_sky_separation_20260918_151359.md), [`snr_stratification_sky_position_20260918_153412.md`](../snr_output/snr_stratification_sky_position_20260918_153412.md)):** Genuine, SNR-monotonic (`80.15° → 77.95° → 74.47°`), `+23.23σ` improvement over the shuffled null, with population-centroid guessing ruled out (`89.41°`).
- **Condition-number unit-artifact diagnosis ([`curriculum_dip_check.py`](../curriculum_dip_check.py)):** Exact closed-form explanation of why `derive_w_iota`'s edge-on dip is a mixed-unit Jacobian artifact, verified to `1.3e-5` max relative error.
- **Table generation pipeline ([`scripts/make_tables.py`](../scripts/make_tables.py)):** Checked all numeric values in `tab_headline.tex`, `tab_bootstrap.tex`, `tab_sky.tex`, and `tab_gate.tex` against `periodic_heads_20261019_125442.csv`, `health_check_20261019_125442.csv`, `bootstrap_ang_mae_20260916_113955.md`, `bootstrap_sky_separation_20260918_151359.md`, `snr_stratification_sky_position_20260918_153412.md`, and `diagnostic_logvar_gate_20260916_085902.md`; all match cleanly.

---

## 7. Prioritized Recommendations

1. **Fix `prereq_checks.py` Step 1.1 and verify directly against `PyCBC` (`IMRPhenomD` + `Detector.antenna_pattern`):**
   - Replace `np.linspace(0, 2π, n_Phi)` with `endpoint=False`.
   - Replace scale-invariant linear `np.corrcoef` with a scale-sensitive / circular observable metric (e.g., $\text{std}(R)$ and circular variance of $\delta$, or mutual information / Fisher information $F_{AA}$ vs. $F_{BB}$).
   - Verify on real `PyCBC` waveforms + `H1`/`L1` antenna patterns which of $2\varphi_c + 2\psi$ vs. $2\varphi_c - 2\psi$ is actually well-constrained at $\cos\iota > 0$, fixing the sign handedness of `curriculum.py`'s `F_plus`/`F_cross` to match LALSuite (`LALComputeDetAMResponse`).
2. **Test `mode: poc` on `cnn_attention` (and at least one other capable trunk, e.g., `cnn_baseline`) with the verified `well_constrained_combo` sign and multi-seed runs (`deterministic_ops: true`):**
   - Do not treat baseline-mode failures as evidence against `2φc ± 2ψ` recoverability (baseline mode has an exact 4-fold symmetry at all inclinations).
   - Evaluate `poc`-mode models directly on **`combo_A` and `combo_B`** in `bootstrap_ang_mae.py`, `snr_stratification.py`, and `inclination_stratification.py`, as `preregistration_lam_retune.md` originally intended.
3. **Retract the false `poc_b` ground-truth-assisted branch-reconstruction claim** from `closing_summary.md`, `original_vs_redo_comparison.md`, `paper_summary.md`, `experiment_index.md`, `NOTES.md`, and `thesis/chapter_phic_psi_degeneracy.{md,tex}` (and `../gw_research_paper/`).
4. **Replace `std_ratio` with direct norm telemetry (`mean(||v||)`, `std(||v||)`) plus `circ_r` / scatter inspection** for any future vector-stability gate, and log learning rate in `history.csv`.
5. **Re-evaluate the `inclination` head on $\cos\hat\iota$ vs. $\cos\iota$** (and test regressing $\cos\iota$ or $|\cos\iota|$ directly, as suggested in `qvalue_carryover.md`), correcting the §4.3/§6.7 claim that `inclination` carries no per-sample signal.
6. **Regenerate Figures 5.2 and 5.3** after updating [`diagnostic_checks.py`](../diagnostic_checks.py#L464-L474) to import `COMBO_LABELS` from `combo_labels.py`, fix Figure 5.2's caption ("7 Round-1 runs"), and fix `range=(0, 2*np.pi)` for true `polarization_angle` in [`analyse_predictions.py`](../analyse_predictions.py#L600) / [`histogram_throwaway.py`](../histogram_throwaway.py#L94).
