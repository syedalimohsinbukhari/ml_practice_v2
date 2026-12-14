# Understanding — working notes on the $\varphi_c/\psi$ redo

This is a growing reference doc, not a narrative log: a running collection of the intricacies, code mechanics, and "wait, why is it built that way" questions that come up while walking through the paper and thesis, written down once so they don't get re-derived from scratch each time.
Its prime concept is the paper's *understanding* — what's currently true about a mechanism and why — not the investigative trail of getting there: open questions, hypotheses tried, dated status updates, and "fix applied" narration belong in `NOTES.md` (or another appropriately-scoped file) as they're worked through, and only the settled result gets written here, once, in reference-document voice.
When a topic's own investigation is worth preserving in detail, cross-reference it from here rather than reproducing it (see §4's closing pointer to `NOTES.md` for the pattern).
It has three tracks, each with its own numbering so none has to be renumbered when the others grow:

- **Active** topics, numbered `N.M` — things currently live in the paper/thesis/code as written. `N` matches the paper's own section-file number in the paper repo (`../gw_research_paper/`) (e.g. §2 ↔ `002_problem-formulation.tex`, §3 ↔ `003_prereq_study.tex`), so the doc section a topic sits under tells you which paper file it documents; `M` is just that topic's own sub-numbering.
- **Deferred** topics, numbered `P.Q` — discussions that did happen, but whose subject is no longer current (a plot element that got removed, an approach that got superseded, etc.). Kept rather than deleted, so the earlier discussion isn't silently lost, but clearly marked as not describing present-day artifacts. Deliberately *not* tied to a paper section number, since by definition they no longer describe what the paper currently says.
- **Tooling** topics, numbered `T.Q` — lessons about the writing/build infrastructure itself (LaTeX macro conventions, `\ensuremath` pitfalls, the paper/Python notation-consistency setup), not about the paper's scientific content. Also not tied to a paper section number, for the opposite reason from Deferred: these are evergreen craft notes that apply across every section rather than documenting one of them.

A topic moves from Active to Deferred in place when its subject stops being current — see §3.6/§P.1 below for the first example.
Tag any such in-place change note with a `date: time` stamp (`YYYY-MM-DD HH:MM`, e.g. `**Change (2026-09-22 11:20):**`) rather than date alone, so multiple same-day changes stay distinguishable.

## Topics so far

**Active**
2. The degeneracy hypothesis under test, the circular (cosine) loss and unit-circle normalization, the von Mises–Fisher sky head, why inclination uses Huber loss, and homoscedastic uncertainty weighting (`transform_utils.py`, `trainer.py`, `losses.py`, `heads_spec.py`, `002_problem-formulation.tex`)
3. Step 1.1 prerequisite-check math and the $\iota$-sweep plot, the curriculum weight, and why its edge-on dip is a unit artifact (§3.8–3.9) (`prereq_checks.py`, `curriculum.py`, `curriculum_dip_check.py`, `003_prereq_study.tex`)
4. The dataset's inclination prior: $\iota$'s true $[0,2\pi)$ support, the face-on/edge-on over-representation direction, the inclination control head's partial mode collapse, and `poc_a` and `tcn` being one configuration (`004_methods.tex`, `003_prereq_study.tex`, `thesis/chapter_phic_psi_degeneracy.{md,tex}`, `inclination_stratification.py`, `ml-gw-search/mlgwsc-1/gen.py`)
5. The diagnostics: the positive controls, why the sky-position head is a weak one, the label audit, and what the gradient trace does and does not show (`005_diagnostics.tex`, `002_problem-formulation.tex`, `heads_spec.py`, `analyse_predictions.py`, `bootstrap_sky_separation.py`, `diagnostic_checks.py`)

**Deferred**
- P.1. $\pi/4$ / $3\pi/4$ reference-point plot annotations (removed from the figure 2026-09-22 11:20)
- P.2. $y=1.0$ "no preference" line, legend, $y$-axis floor, and face-on/edge-on subtitle arrows (removed from the figure 2026-09-22 11:42, so it can go straight into the paper without clutter)

**Tooling**
- T.1. The paper's notation-macro convention (`../gw_research_paper/000_preamble.tex`), and two `\ensuremath` pitfalls found while extending it

---

# Active

## 2. The circular (cosine) loss and unit-circle normalization

### 2.1 The unit-circle encoding, and three different normalization implementations

Every periodic head (`002_problem-formulation.tex`, "Circular regression framework") outputs a raw two-vector $\mathbf{v}\in\mathbb{R}^2$, which the paper says is projected onto the unit circle by $\hat{\mathbf{u}} = \mathbf{v}/\sqrt{\max(\|\mathbf{v}\|^2,\varepsilon)}$, $\varepsilon=10^{-8}$.
In code, this normalization exists in **three** slightly different forms, and the training one is the one that matches that formula.

The one actually used in training (`transform_utils.py:131-136`, `tf_normalize_unit`):

```python
sq = tf.reduce_sum(tf.square(z), axis=-1, keepdims=True)
norm = tf.sqrt(tf.maximum(sq, eps))        # max on ‖v‖², not ‖v‖
return z / norm
```

This clamps $\|v\|^2$, not $\|v\|$, so with $\varepsilon=10^{-8}$ the floor on $\|v\|$ is $\sqrt{10^{-8}}=10^{-4}$, four orders of magnitude higher than in $\max(\|v\|,10^{-8})$.

A second, NumPy-only variant (`transform_utils.py:28-44`, `normalize_unit`, used by validation scripts, not training) uses an *additive* epsilon instead of a clamp at all:

```python
norm = np.sqrt(z[..., 0] ** 2 + z[..., 1] ** 2) + eps
```

Its docstring claims it "reuses the same epsilon convention as the vMF head's `mu_raw` normalisation" (`src/gwml/training/losses.py:52-55`) — and that vMF normalization uses $\max(\|v\|,\varepsilon)$, a floor on the norm itself, unlike either periodic-head variant above.
So the periodic-head normalization (the one $\varphi_c$/$\psi$/$\text{combo}_A$/$\text{combo}_B$ actually train through) matches the paper and differs from the vMF head, although the NumPy helper's docstring suggests one shared convention.

This is harmless in practice: it only changes behavior when $\|v\|$ is within $10^{-8}$–$10^{-4}$ of zero, which isn't the collapse mode actually observed anywhere in this study — collapsed heads concentrate at a fixed *angle* with a well-behaved $\|v\|$ (that's the entire premise of the $\sigma_\text{head,target}$/std-ratio diagnostic, §3.5's sibling concept for the raw-magnitude axis rather than the sweep-ratio axis), not at the origin.

### 2.2 The loss formula, and where it's actually computed

$$
L_{\text{circ}} = 1 - \hat{\mathbf{u}}_{\text{pred}}\cdot\mathbf{u}_{\text{true}} = 1 - \cos\Delta\theta
$$

Since both vectors are unit-normalized, their dot product is exactly $\cos(\Delta\theta)$, the cosine of the angular difference — so $L_{\text{circ}}\in[0,2]$, zero when the prediction is exact, smoothly increasing (no discontinuity) as the angular error grows.
This is what makes it a *circular* loss: an angle near $0$ and an angle near $2\pi$ are treated as close, unlike a naive MSE on the raw angle value, which would see them as maximally far apart despite being adjacent on the circle.

Confirmed literally as `1.0 - tf.reduce_sum(pred * true, axis=-1)`, computed **inline**, independently, at three separate call sites in `trainer.py`:

- Baseline mode ($\varphi_c$, $\psi$ individually): lines 420, 425.
- PoC mode ($\text{combo}_A$, $\text{combo}_B$, built via `tf_complex_mul`/`tf_complex_mul_conj`/`tf_double_angle` in `_build_combo_vectors`, lines 268-316): lines 462-467.
- `CircularMetric.update_state` (lines 58-80) — a parallel, metrics-only reimplementation of the identical formula, used only for logging `circular_loss_<head>`, not for gradients.

A standalone `circular_loss()` function also exists (`transform_utils.py:98-117`, same one-line formula, docstring: `"Isotropic circular loss: L = 1 − dot(pred, true) = 1 − cos(Δθ)"`) but is **not** actually in the training gradient path — it's called elsewhere in `transform_utils.py` only for an unrelated self-consistency/roundtrip check (lines 253-254).
So there are effectively three independent inline copies of the same formula rather than one shared function every head routes through — a minor DRY gap, not a semantic inconsistency, since all three are algebraically identical.

### 2.3 Order of operations: curriculum weight → mean → uncertainty weighting

The per-sample circular loss (shape `(N,)`) is reduced to a scalar in stages, not applied directly:

1. Per-sample loss computed (§2.2).
2. Reduced to a mean — in PoC mode, curriculum-weighted by $w(\iota)$ first (`trainer.py:499-500`; $w(\iota)$ itself is §3's `curriculum.py` derivation, the same function whose face-on/edge-on endpoints are discussed in §3.2/§3.3).
3. Kendall-style homoscedastic uncertainty weighting applied to that mean: `total += exp(-s_h) * loss_mean + s_h` (`trainer.py:422,427,505-506`), matching the parent `MultiHeadTrainer._total_loss` pattern (`src/gwml/training/losses.py:239`).

One real subtlety in PoC mode: the curriculum weight is baked into the mean *before* the uncertainty weight $s_h$ ever sees it.
So the learned per-head uncertainty $s_A$/$s_B$ cannot distinguish "this combo is intrinsically hard to learn" from "this combo was already down-weighted by the curriculum at the inclinations in this batch" — both show up to the uncertainty-weighting stage as the same thing: a smaller loss mean. This doesn't invalidate either mechanism on its own terms, but it means the two weighting schemes aren't fully independent axes of adjustment the way their separate motivations (curriculum: which combo is *informative* at this $\iota$; uncertainty: which head is *harder* overall) might suggest.

### 2.4 The degeneracy hypothesis under test, sentence by sentence

`002_problem-formulation.tex`'s hypothesis paragraph does four separate jobs.

**The null.** $\varphi_c$ and $\psi$ carry no *strain-only* recoverable signal for this population, in this architecture and loss family.
"Strain-only" means no inclination input and no other side information: $\iota$ appears only as a control output head.
"This architecture and loss family" scopes the claim to point-estimating regression networks, so a posterior estimator is not covered.

**What "no signal" would look like.** A point estimate can then do no better than the optimal constant, which scores the null baselines of §2's circular-regression framework: circular loss $1$, ang_MAE $\pi/2$ for $\varphi_c$ and $\pi/4$ for $\psi$.
That is how a null result is recognized in the results.

**Why a null is expected.** Both angles enter the strain doubled (§3.3), so in the face-on limit the likelihood constrains only $2\varphi_c \pm 2\psi$ and leaves the orthogonal direction flat; away from face-on the two angles separate only partially.
The degeneracy is therefore exact only at face-on, not "for most of the population": about 29% of the dataset is near face-on (§4.2), and the preference ratio falls to roughly $1.0$–$1.1\times$ near edge-on rather than the orthogonal direction becoming unconstrained everywhere.

**The alternative, and how it was tested.** Even if the individual angles are unrecoverable, the combinations $2\varphi_c + 2\psi$ and $2\varphi_c - 2\psi$ might be learnable, since one is always better constrained than the other (§3.5).
The test is the combination-space parameterization (the `poc_b` heads) with a curriculum weight that favors a combination where the current inclination makes it informative.
The idealized weight would follow the condition number of the local $(\varphi_c,\psi)\to(R,\delta)$ Jacobian, which diverges at face-on and is finite away from it; the measured curve is non-monotonic, but its edge-on dip is a unit artifact of that condition number (§3.9) and no scale-free replacement has been derived, so training uses $w(\iota)=\sin^2\iota$ instead (§3.8).
The hope was that this recovers structure a per-angle head misses; the result is that it does not.

### 2.5 The null baselines, and which units each lives in

For a target uniform on its period $T$ and any fixed prediction, two baselines hold, and they are measured in different places.

- **Circular loss $=1$.** $\mathbb{E}[1-\cos\Delta\theta]=1$ when $\Delta\theta$ is uniform on the circle. This applies only to the heads trained with the circular loss, $\varphi_c$ and $\psi$ (baseline mode), or $\text{combo}_A$/$\text{combo}_B$ (PoC mode).
- **Wrap-aware $\text{ang\_MAE}=T/4$.** The residual is wrapped by the head's own period to $[-T/2,T/2)$ (`signed_error` in `transforms.py`), so $|\Delta|$ is uniform on $[0,T/2]$ with mean $T/4$: $\pi/2\approx1.5708$ for $\varphi_c$ and $\iota$ ($T=2\pi$), $\pi/4\approx0.7854$ for $\psi$ ($T=\pi$).

Two details that are easy to miss:

- **$\psi$ lives in two unit systems.** The $\psi$ head encodes $2\psi$ (§2.1, $T=\pi$), so its circular loss is $1-\cos(2\Delta\psi)$, a function of the *doubled* angle error. $\text{ang\_MAE}$, by contrast, is measured in $\psi$ itself, with residuals wrapped by $\pi$. Both give the stated baselines, but they are not the same quantity.
- **$\iota$ has an $\text{ang\_MAE}$ baseline but no circular-loss baseline.** The inclination head keeps the periodic two-vector encoding yet trains with Huber loss on the raw output vector, with no normalization and no circular loss anywhere in its path. Its $\pi/2$ baseline is the right one for the metric; "circular loss $=1$" does not describe it.

Checked numerically (400k uniform draws, a fixed arbitrary prediction): mean circular loss $1.0001$/$1.0011$/$0.9999$ and $\text{ang\_MAE}$ $1.5708$/$0.7859$/$1.5708$ for $\varphi_c$/$\psi$/$\iota$, against $T/4$ of $1.5708$/$0.7854$/$1.5708$; encode → decode round-trips to about $10^{-8}$, and the `(sin, cos)` complex products reproduce $\theta_1\pm\theta_2$ and $2\theta$ to about $10^{-15}$.

### 2.6 What `circ_r` and `std_ratio` actually measure

**`circ_r`.** The mean resultant length $\|\text{mean}(\hat{\mathbf{u}})\|\in[0,1]$, computed in `analyse_predictions.circular_stats` from the *decoded* angles (already unit vectors, so the raw norm is discarded); for $\psi$ the angle is mapped by $2\pi/T$ with $T=\pi$, so it is the resultant of $2\psi$.
It is $1$ exactly when every prediction shares one angle. For $n$ uniform angles its mean is $\approx\sqrt{\pi}/(2\sqrt{n})$, which is $0.0125$ for $n=5000$, matching the label audit (all $\le0.013$).
It is one-sided evidence: $\to1$ implies a single-mode collapse, but $\approx0$ does not rule out collapse. A two-point antipodal collapse reads $0.002$, and several preferred angles (the inclination head, $0.32$–$0.60$) read only partially.

**`std_ratio`.** `StdRatio` in `losses.py` flattens both components of `y_pred` and `y_true` into one pool before taking each standard deviation. For uniform angles the target pool has std $1/\sqrt2$.
- *Angularly spread predictions with raw norm $r$:* the ratio equals $r$ (checked: $0.50$, $1.00$, $1.50$ for $r=0.5,1,1.5$). This is the case the $[0.5,2.0]$ band is meant for.
- *All predictions at one encoded angle $\theta_0$, unit norm:* the pooled values are $\{\sin\theta_0,\cos\theta_0\}$, whose std is $|\sin\theta_0-\cos\theta_0|/2$, so the ratio is $|\sin(\theta_0-\pi/4)|$. It is $0$ at $45^\circ$, $1$ at $135^\circ$ and $315^\circ$, $0.92$ at $111.4^\circ$, $0.31$ at $206.8^\circ$ (all checked numerically).
So for a collapsed head the reading tracks where it collapsed, not its norm, and can land inside the healthy band.

**Why the $\lambda=0.10$ pass was predictable.** `poc_b`'s $\varphi_c$ collapsed near $111^\circ$ at $\lambda=0.01$, which predicts about $0.92$; the gate read $0.930$ at $\lambda=0.10$. Its $\psi$ collapsed at $2\psi\approx207^\circ$ (predicts $0.31$; gate readings $0.25$–$0.53$). The collapse angle at $\lambda=0.10$ itself was not measured, so this is consistent with, not a proof of, the mechanism.

### 2.7 The von Mises–Fisher sky head

**Why a spherical head.** Sky position (declination, RA) is converted to a unit vector $\hat{\mathbf{n}}\in S^2$ by `radec_to_unit_vector` and trained jointly.
This replaced the older pair of per-angle heads (`ra` periodic, `declination` unit-affine), which discarded the two-dimensional structure on the sphere; RA also becomes degenerate at the poles, so per-axis errors are misleading there (`heads_spec.py`, `sky_transform.py`).

**The distribution.** The von Mises–Fisher density on $S^2$ is the spherical analogue of a Gaussian:
$$
f(\mathbf{x}\mid\mu,\kappa)=\frac{\kappa}{4\pi\sinh\kappa}\,e^{\kappa\,\mu\cdot\mathbf{x}},
$$
with mean direction $\mu$ and concentration $\kappa>0$.
On $S^2$ the normalizing constant is closed-form, so the negative log-likelihood is exact, with no Bessel functions or sampling:
$$
-\log f=-\log\kappa+\log 4\pi+\log\sinh\kappa-\kappa\,\mu\cdot\mathbf{x}.
$$
`vmf_nll_loss` in `losses.py` implements exactly this; the density integrates to $1$ numerically for $\kappa=0.1,1,10,50$.

**What the network outputs.** Two tensors, `mu_raw` (3 values, unconstrained) and `kappa_raw` (1 value).
`mu_raw` is normalized inside the loss with $\max(\|\cdot\|,10^{-8})$, the paper-literal clamp that the periodic heads do not use (§2.1).
$\kappa=\operatorname{softplus}(\kappa_\text{raw})+0.1$; the $0.1$ floor keeps $-\log\kappa$ finite as $\kappa\to0$.
$\log\sinh\kappa$ is computed as $\kappa+\log(1-e^{-2\kappa})-\log2$ so that it stays stable for large $\kappa$.

**$\kappa$ is a per-sample confidence.** The head predicts a concentration for every input, so it is heteroscedastic in the sense of §2.9: a large $\kappa$ is rewarded only if $\mu$ is close to the truth, and penalized by the $-\kappa\,\mu\cdot\mathbf{x}$ term otherwise.
For fixed predictions, the best $\kappa$ solves $\coth\kappa-1/\kappa=\bar R$, where $\bar R$ is the mean of $\mu\cdot\mathbf{x}$ (checked: true $\kappa=0.5,5,50$ are recovered by both direct minimization and this equation).

**Reference values.**
- Null: for a uniform direction the loss tends to $\log4\pi\approx2.531$ as $\kappa\to0$ ($2.5327$ at the floor with $\mu\cdot\mathbf{x}=0$), and the mean great-circle separation is $90^\circ$.
- For large $\kappa$ the mean angular error is $\approx\sqrt{\pi/(2\kappa)}$ ($10.2^\circ$ at $\kappa=50$, $33.0^\circ$ at $\kappa=5$); the approximation fails below $\kappa\approx5$.

**How it is used downstream.** Evaluation uses only $\mu$, as great-circle separation (§5.2); $\kappa$ is not used.
For vMF heads the trainer tracks mean $\kappa$ instead of per-axis MAE, $R^2$ and `std_ratio` (`head_kappa`), and skips the variance penalty, because those statistics on three unit-vector components are not physically meaningful.
So `std_ratio` (§2.6) does not apply to the sky head.

### 2.8 Why inclination uses Huber loss

**It is the registry default, not a per-head choice.** `HeadSpec.loss` defaults to `"huber"` (`heads_spec.py:57`), and every head that does not declare `"vmf"` gets `keras.losses.Huber(delta=1.0)`.
`heads_spec.py` itself argues the general case: a periodic parameter is a $(\sin,\cos)$ pair, so "the standard Huber loss on the pair is correct, with no wraparound discontinuity ever reaching the loss".
The redo's trainers override this only for $\varphi_c$ and $\psi$ (circular loss, because the combination construction needs unit vectors, §2.1–2.3).
`_other_heads_loss` then treats every remaining head, inclination included, "identically to a standard training run".
No document searched (the redo directory, the thesis chapter, and the original experiment's trace note) gives an inclination-specific reason beyond that default; what is documented is the consequence (`experiments/phic_psi_poc/inclination_loss_trace.md`; `thesis/chapter_phic_psi_degeneracy.md`, where inclination is kept out of the positive-control list for exactly this reason).

**How the two losses differ.** For unit vectors, $1-\mathbf{a}\cdot\mathbf{b}=\tfrac12\|\mathbf{a}-\mathbf{b}\|^2$ (checked to $10^{-16}$), so the circular loss is a squared chord distance, the same shape as Huber's quadratic zone.
The difference is where $\mathbf{a}$ comes from:
- *Circular loss:* the prediction is normalized first, so the loss is blind to $\|\mathbf{v}\|$. That blindness plus the $1/\|\mathbf{v}\|$ in the backward pass of the normalization is what caused the gradient pathology fixed by the magnitude penalty $\lambda$.
- *Huber on the raw pair:* the minimum is at $\mathbf{v}_\text{pred}=\mathbf{v}_\text{true}$, which has $\|\mathbf{v}\|=1$, so the loss is magnitude-sensitive and has no such pathology. Its per-component residuals lie in $[-2,2]$, quadratic for $|r|\le1$ and linear beyond.

So inclination's partial mode collapse (§4.3) cannot be the normalization mechanism that affected $\varphi_c/\psi$, and comparing the two heads mixes two different loss paths (the threats-to-validity point in `008_discussion.tex`).

**The optimal constant.** For an unlearnable target the best constant under an $L_2$-type loss on the pair is the mean of $(\sin\iota,\cos\iota)$.
With the correct prior $\iota\sim\mathrm{Uniform}[0,2\pi)$ that is $(0,0)$; the "$(0.637,0)$" quoted in the original trace document is the mean for $\mathrm{Uniform}[0,\pi)$ (checked: $0.637,0.000$), which is the superseded support assumption of §4.1.

### 2.9 Homoscedastic uncertainty weighting

**What it is.** Kendall, Gal & Cipolla (2018) weight a multi-task loss by learned noise levels.
Each head $h$ has one learnable scalar $s_h=\log\sigma_h^2$, initialized at $0$, and the total loss is
$$
L=\sum_h\left(e^{-s_h}L_h+s_h\right)
$$
(`losses.py:239`, `trainer.py`).
It comes from a Gaussian likelihood with a task-specific noise variance, $-\log p=\tfrac1{2\sigma^2}L+\tfrac12\log\sigma^2$; the code drops the factors of $\tfrac12$, which only rescale.
"Homoscedastic" means the variance is constant across samples but differs between heads, in contrast to the per-sample $\kappa$ of the vMF head (§2.7).

**What it does.** For fixed $L_h$ the optimum is $s_h^*=\log L_h$, so the effective weight is $e^{-s_h^*}=1/L_h$ (checked: $L=0.5\to2.0$, $L=4\to0.25$).
The $+s_h$ term stops the trivial solution $s_h\to\infty$, which would drive every weight to zero.
Heads with large loss are down-weighted and heads with small loss are up-weighted, which equalizes gradient scale across heads.

**Why it is useful here.** The heads have different units and loss types: Huber on z-scored scalars, a circular loss in $[0,2]$, a vMF NLL in nats.
A single hand-set weight vector would need tuning per head and would not transfer between configurations.
The learned weights are also exposed as metrics (`weight_<head>`, $=e^{-s_h}$), so the training log shows which heads the data constrains.

**The clamp.** $s_h$ is clamped to $[-3,3]$ (`log_var_clamp`, `ClampConstraint`), so the weight lies in $[e^{-3},e^{3}]\approx[0.05,20.1]$.
The upper end binds for very well-learned heads: $L=0.01$ would want a weight of $100$ and gets $20.1$.
The lower end exists so that uncertainty weighting cannot drive a head's weight toward zero and entrench a collapse (`losses.py` docstring).

**Consequences to keep in mind (inferred from the optimum above).**
- A head at the null ($\varphi_c/\psi$, $L\approx1$) settles at $s\approx0$, a weight near $1$, while well-learned heads get weights above $1$. The scheme therefore does not switch an unlearnable head off; it still contributes a unit-weight share of gradient to the shared trunk.
- In PoC mode the curriculum weight is applied inside $L_h$ before $s_h$ sees it (§2.3), so the two weighting schemes are not independent.
- If one head's training loss shrinks quickly (for example through memorization), it can pull every head toward the same clamp ceiling and erase the per-head signal (`losses.py` docstring, citing `q_head_action_plan.md`).

## 3. Step 1.1 prerequisite-check math and the $\iota$-sweep plot

### 3.1 $\iota$'s domain vs. $\psi$'s domain — two unrelated facts that both involve $\pi$

$\iota$ (inclination) is the angle between the binary's orbital angular momentum and the line of sight.
It is a genuine geometric angle between two vectors, so it ranges over $[0,\pi]$ with no periodicity: $\cos\iota$ sweeps its full range $[-1,1]$ exactly once.
$\iota=0$ and $\iota=\pi$ are both "face-on" in the sense of zero inclination, but they are not the same physical configuration — they are mirror images (prograde vs. retrograde orbital sense as seen by the detector).

$\psi$ (polarization angle) is a different kind of quantity: it enters the waveform doubled ($F_+$/$F_\times$ depend on $2\psi$, see §3.3 below), so $\psi$ and $\psi+\pi$ produce an identical detector response.
Its true period is $\pi$, which is why the circular-regression head for $\psi$ encodes $2\psi$ and its domain is written $[0,\pi)$ (`002_problem-formulation.tex`, "the scientific targets are ... $\psi \in [0,\pi)$, period $\pi$").

These two $\pi$s are coincidental, not causally related.
$\iota$'s range is $[0,\pi]$ because that is what "angle between two vectors" means.
$\psi$'s period is $\pi$ because of how it enters the waveform.
Neither fact derives from the other.

### 3.2 Why the sweep and the plot split at $\iota=\pi/2$

The split point is a third, independent fact, and it is the one with real physical content: $\cos\iota$ changes sign at $\iota=\pi/2$, and that sign change directly flips which sum/difference combination is better-constrained.

From `curriculum.py:29-36`:

```python
def _k1(iota):  # h_plus amplitude coefficient
    return (1.0 + np.cos(iota) ** 2) / 2.0

def _k2(iota):  # h_cross amplitude coefficient
    return np.cos(iota)
```

$h_+$'s coefficient depends on $\cos^2\iota$ — always positive, never flips sign as $\iota$ crosses $\pi/2$.
$h_\times$'s coefficient is $\cos\iota$ itself — it changes sign exactly at $\iota=\pi/2$.
Since the detector strain is $F_+ h_+ + F_\times h_\times$ (`curriculum.py:64-88`, `detector_signal`), that sign change in $h_\times$'s amplitude is what causes the well-constrained combination to flip between $\text{combo}_B$ (for $\cos\iota>0$) and $\text{combo}_A$ (for $\cos\iota<0$) — the "clean sign flip" reported in `003_prereq_study.tex`.

`prereq_checks.py:193-194` builds the sweep as two separate grids matching this physical boundary, not an arbitrary bisection:

```python
sweep_iotas_pos = np.linspace(0.05, np.pi / 2 - 0.02, n_iota_sweep)  # cos ι > 0
sweep_iotas_neg = np.linspace(np.pi / 2 + 0.02, np.pi - 0.05, n_iota_sweep)  # cos ι < 0
```

### 3.3 The waveform and antenna pattern, in full

For reference, the four functions that everything above derives from (`curriculum.py:39-61`):

$$
\begin{aligned}
h_+ &= k_1(\iota)\cdot\cos(2\Phi+2\varphi_c), \quad k_1(\iota) = \tfrac{1+\cos^2\iota}{2} \\
h_\times &= k_2(\iota)\cdot\sin(2\Phi+2\varphi_c), \quad k_2(\iota) = \cos\iota \\
F_+ &= a\cos(2\psi) + b\sin(2\psi) \\
F_\times &= b\cos(2\psi) - a\sin(2\psi)
\end{aligned}
$$

$(a,b)$ are sky-position-derived antenna coefficients, held fixed per sky draw.
$\varphi_c$ and $\psi$ both enter doubled, which is the entire reason a single combination ($2\varphi_c \pm 2\psi$) — not $\varphi_c$ and $\psi$ separately — is the physically meaningful, potentially-recoverable quantity in the face-on limit.

### 3.4 $\text{combo}_A$ / $\text{combo}_B$ — definitions and the shared label convention

$$
\text{combo}_A = 2\varphi_c+2\psi, \qquad \text{combo}_B = 2\varphi_c-2\psi
$$

Confirmed directly in `prereq_checks.py:145-147`'s own comment, and used consistently across `trainer.py`, `transform_utils.py`, `plot_certified_memorization.py`.
Because $\text{combo}_A+\text{combo}_B=4\varphi_c$ and $\text{combo}_A-\text{combo}_B=4\psi$, converting a swept combo grid value back to physical $(\varphi_c,\psi)$ divides by 4, not 2 (`prereq_checks.py:154-155`).

The name → LaTeX-label mapping used for plots/log messages is centralized in `combo_labels.py`:

```python
COMBO_LABELS: dict[str, str] = {
    "combo_A": r"$2\phi_c+2\psi$",
    "combo_B": r"$2\phi_c-2\psi$",
}
```

Import it with a flat `from combo_labels import COMBO_LABELS` — `phic_psi_poc-redo` has a hyphen in its name and cannot be a real Python package, so every script in this directory already relies on flat same-directory imports (e.g. `trainer.py`'s `from curriculum import tf_w_iota`), and any script physically in this directory gets it auto-added to `sys.path`.
Add new combo names here if they're ever introduced; consuming dicts should reference `COMBO_LABELS["combo_A"]` etc. explicitly rather than `**`-unpacking it into a larger unrelated dict (e.g. `plot_certified_memorization.py`'s `log_var_targets`, which also has non-combo head names like `coa_phase`, `mchirp`).

### 3.5 The correlation-ratio sweep: what $\text{mean}_A$/$\text{mean}_B$ actually measure

`_correlations_at_iota` (`prereq_checks.py:139-185`) is the function both the sweep and the reference points in §3.6 call.
At a given $\iota$, for each of 200 sky-position draws:

- Hold $\text{combo}_B$ fixed at a random value, sweep $\text{combo}_A$ across a grid, decode each swept value back to $(\varphi_c,\psi)$, build the detector signal, and project it onto $(R,\delta)$ — the amplitude and phase of the signal's $2\Phi$-frequency component (`curriculum.py:91-108`, `project_to_R_delta`). Correlate the swept $\text{combo}_A$ grid against the resulting $R$ and $\delta$ sequences → `cA_corr_R`, `cA_corr_delta`.
- Do the mirror-image test for $\text{combo}_B$: hold $\text{combo}_A$ fixed, sweep $\text{combo}_B$, correlate against $R$/$\delta$ → `cB_corr_R`, `cB_corr_delta`.

Both combos get the identical treatment — this is not "$\text{combo}_A$ tested against a slew of $\text{combo}_B$ values"; each combo is independently swept while the other is held fixed, and each combo's own effect on the observable is measured on its own terms.

$R$ and $\delta$ are two different observable channels (amplitude and phase).
A combo could constrain the signal through either one, so `prereq_checks.py:181-182` sums both correlations rather than picking one:

```python
mean_A = np.mean(cA_corr_R) + np.mean(cA_corr_delta)
mean_B = np.mean(cB_corr_R) + np.mean(cB_corr_delta)
```

Whichever mean is larger, that combo "wins" (is better-constrained) at that $\iota$.
The ratio computed at every $\iota$ (sweep points and reference points alike) is $\max(\text{mean}_A,\text{mean}_B)/\min(\text{mean}_A,\text{mean}_B)$ — always $\geq 1$ by construction, with $1.0$ meaning "no preference between the two combos."

### 3.6 The $\pi/4$ / $3\pi/4$ reference points

`prereq_checks.py:216-247` picks exactly two fixed inclinations, $\iota=\pi/4$ (representing $\cos\iota>0$) and $\iota=3\pi/4$ (representing $\cos\iota<0$), and calls `_correlations_at_iota` on them a second time, independently of the sweep loop.
This is not the sweep curve's value at those points — it is a fresh calculation, with its own 200-sky-position bootstrap (`n_boot` resamples) to attach a 95% CI to the ratio.

The reason two extra calls exist at all: the sweep gives the trend, but a single citable number-with-error-bar needs one fixed point to bootstrap around, so $\pi/4$/$3\pi/4$ were chosen as roughly-representative midpoints of each half-range.
These are still the numbers `003_prereq_study.tex` quotes as "population-bootstrapped mean ratios": $1.17\times$ (95% CI $[1.11,1.24]$) at $\pi/4$, $1.19\times$ (95% CI $[1.12,1.26]$) at $3\pi/4$ — this computation and its use in the paper are still current.

**Change (2026-09-22 11:20 and 11:42):** these numbers, and the $y=1.0$/legend/subtitle scaffolding described in the original version of this section, used to be drawn directly on `sweep_1_1_ratio_vs_iota.png`.
Both rounds of that plot-level presentation were removed from `_plot_ratio_vs_iota`, deliberately, so the figure is clean enough to go straight into the paper without clutter — see §P.1 and §P.2 for what each round removed and why.
The reference-point numbers themselves are still computed exactly as described above and still get printed to the console (`prereq_checks.py:260-264`) and appended as trailer rows in `sweep_1_1_ratio_vs_iota.csv` (`_export_sweep_csv`, `prereq_checks.py:328-332`) — only the figure-level presentation is gone, not the computation or its role in the paper text.

### 3.7 Reading `sweep_1_1_ratio_vs_iota.png` (current script version)

As of §P.1/§P.2, the figure is deliberately minimal: a bare two-panel scatter, nothing else drawn on it.

- **Scatter points:** the sweep from §3.2/§3.5, one point per $\iota$, colored by which combo won at that $\iota$ (orange/`C0` = $\text{combo}_A$, blue/`C1` = $\text{combo}_B$ — see `_plot_ratio_vs_iota`'s `colors_pos`/`colors_neg` list comprehensions). This is the only data series on the plot.
- **Panel titles ("$\cos\iota>0$" / "$\cos\iota<0$"):** just the regime each panel covers ($\iota\in[0,\pi/2)$ and $\iota\in(\pi/2,\pi]$ respectively — §3.2); no face-on/edge-on reading guide is drawn anymore (§P.2), so pair this with §3.1/§3.2 above if the direction along the x-axis isn't obvious from the axis label alone.
- **Axis labels:** `$\iota$ [rad]` (x, both panels) and `Correlation ratio` (y, left panel only — `sharey=True` makes the right panel's axis redundant).
- **No $y=1.0$ line, no legend, no $y$-axis floor:** removed in §P.2. The ratio is still, structurally, $\max(\text{mean}_A,\text{mean}_B)/\min(\text{mean}_A,\text{mean}_B) \geq 1$ (§3.5) — that mathematical/physical floor still exists, it's just not drawn on the figure; see §P.2 for the reasoning that was previously attached to that line.
- **The empty box in each panel's top-left corner:** an unstyled artifact — a legend frame with no handles/labels rendered inside it (no `.legend()` call remains in `_plot_ratio_vs_iota`, so this is most likely a leftover default from `update_style()`'s global rcParams, not something the function draws on purpose). Cosmetic only; doesn't carry information.
- **If you want the $\pi/4$/$3\pi/4$ numbers, or the removed annotations/line, alongside the figure:** the numbers are in the console log and the CSV's trailer rows (§3.6); what the annotations/line used to look like is in §P.1/§P.2.

### 3.8 The curriculum weight $w(\iota)$: a measured Jacobian-condition-number curve exists, but training uses the simpler analytic fallback

`curriculum.py`'s `derive_w_iota` computes $w(\iota)$ empirically, not by guessing.
At a fixed reference $(\varphi_c,\psi)$, for a set of random sky-position $(a,b)$ draws (50 by default in `derive_w_iota`; the prerequisite run that produced the numbers quoted below used 200 draws and a 200-point $\iota$ grid), it sweeps $\iota$ across $[0,\pi/2]$ and at each point computes the **Jacobian condition number** of the map $(\varphi_c,\psi)\to(R,\delta)$ (`_jacobian_condition_number`: central finite differences, then the ratio of largest to smallest singular value of the resulting $2\times2$ Jacobian).
A high condition number means that map is nearly singular — two input directions are collapsing onto barely-distinguishable observables, i.e. genuinely degenerate at that $\iota$.
Weight is set $\propto1/\text{cond}(J)$, averaged across the 50 sky draws, normalized to max $1$, then smoothed by linear interpolation on $\cos^2\iota$ — chosen specifically because an earlier unconstrained polynomial fit produced negative weights and residuals larger than the function's own range, an already-fixed, unrelated problem.
Result: $w(\text{face-on})=0.0000$, rising to a peak $\approx0.9956$ near $\iota\approx0.789$, then *falling back down* to only $w(\text{edge-on})=0.1416$ — an intermediate-peak shape, not a monotonic one (the dip is a unit artifact, §3.9).
The edge-on value is sampling-sensitive: the function's defaults (50 draws, 100 points, seed 42) give $w(\text{edge-on})=0.1174$, 200 draws give $0.1417$, and other seeds and sample sizes land between $0.117$ and $0.142$; the peak stays at $\approx1$ near $\iota\approx\pi/4$.

In `trainer.py` the weight multiplies only the poorly-constrained combination; the well-constrained one keeps weight $1$, and the roles swap when $\cos\iota<0$ (`sign_dependent_combo`).
Training instead uses `w_iota_default`, the simple closed-form $w(\iota)=1-\cos^2\iota=\sin^2\iota$: zero at face-on (matching the measured curve there), but monotonically increasing all the way to $1$ at edge-on, unlike the measured curve's dip.
Reason for the choice: the measured curve's edge-on dip is ambiguous — it could be real physics (this quasi-linear map genuinely re-degrading near edge-on, for a reason the simple face-on/edge-on story doesn't capture), or a harness artifact (the fixed reference $(\varphi_c,\psi)$ point, the specific sky-position sampling, or the interpolation smoothing itself), and at the time nobody had independently verified which (it has since been checked, §3.9).
Baking an unverified dip directly into the training signal risks telling the network to under-weight edge-on samples — exactly the regime §3.5's own analytic sweep says is *least* degenerate — for no confirmed reason.
The fallback is the conservative choice for a first training pass: it encodes only the one certain fact (exact degeneracy at face-on) and adds no unverified assumption beyond that.
`build_w_iota_from_fit` exists to swap in the measured curve later; §3.9 found its edge-on dip to be a unit artifact, so it should not be used with the curve as shipped.

**Change (2026-11-01 12:05 +05:00):** the edge-on dip has been checked and is a unit artifact of the metric; the settled result is §3.9.
The reasoning above ("could be real physics or a harness artifact") is kept because it is why `sin²ι` was chosen at the time.

### 3.9 The edge-on dip in the fitted weight is a unit artifact of the condition number

**What was checked.** `curriculum_dip_check.py` recomputes the `derive_w_iota` curve while changing only how $R$ enters the Jacobian, at the prerequisite run's resolution (200 sky draws, 200-point $\iota$ grid, seeds 42, 1, 2, fixed reference $(\varphi_c,\psi)=(0.5,0.3)$).
Variants: $R$ as shipped, $R\times0.01$, $R\times100$ (pure unit changes), and $\log R$ (a dimensionless row).
Two further variants repeat raw $R$ and $\log R$ on an exactly periodic phase grid (see "A second flaw" below).
Controls, all passing: the raw variant reproduces `derive_w_iota`'s `w_raw` to $2\times10^{-16}$; $w=0$ at face-on in every variant; the closed form below matches the numerical $\kappa$ (max relative error $1.3\times10^{-5}$ over 600 draws and 3 row scales).
Output: `curriculum_dip_output/curriculum_dip_20261101_115902.{log,md}`.

**Why the condition number depends on units.** The Jacobian has one row in raw-$R$ units (a projection sum, $R=\tfrac N2\,r\,g(\beta)$) and one in radians.
A condition number is not invariant to rescaling one row, so $\kappa$, and therefore $w\propto1/\kappa$, depends on how $R$ is normalised.
On an exactly periodic phase grid, with $a=r\cos\alpha$, $b=r\sin\alpha$, $\beta=2\psi-\alpha$ and $g=\sqrt{k_1^2\cos^2\beta+k_2^2\sin^2\beta}$:
$$
R=\tfrac N2\,r\,g(\beta),\qquad \delta=2\varphi_c+\operatorname{atan2}(k_2\sin\beta,\,k_1\cos\beta),\qquad
J=\begin{pmatrix}0&p\\2&q\end{pmatrix},
$$
$$
p=2\cdot\tfrac N2\,r\,g'(\beta),\qquad q=\frac{2k_1k_2}{k_1^2\cos^2\beta+k_2^2\sin^2\beta},\qquad
\kappa+\frac1\kappa=\frac{p^2+q^2+4}{2|p|}.
$$
At face-on $k_1=|k_2|$, so $g$ is constant, $p=0$ and $\kappa$ diverges: this is the exact degeneracy, and the reason $w(\text{face-on})=0$.
Away from face-on, $p$ carries the raw-$R$ factor $N\,r/2$ (about $100$ for $N=200$), so rescaling $R$ moves the crossover between the regime where $p$ is small (the weight tracks the degeneracy) and the regime where $p$ is large and $\kappa\approx|p|/2$ (the weight tracks how sensitive the raw amplitude is, which is not a degeneracy measure).
The formula is verified; the reading of the two regimes is inferred from it.

**What the numbers show** (seed 42 unless stated; shipped grid):

| variant | edge-on $w$ | peak $\iota$ |
|---|---|---|
| $R\times100$ | $0.081$ | $0.68$ |
| $R$ as shipped | $0.142$ | $0.77$ |
| $R\times0.01$ | $1.000$ | $1.57$ |
| $\log R$ | $1.000$ | $1.57$ |

A feature whose size and position move under a pure unit change is not a property of the physics.
With the dimensionless $\log R$ row the weight peaks at edge-on ($w=1.000$) in all three seeds, on both phase grids.
$R\times0.01$ is not a clean fix: at seed 2 its edge-on weight is $0.097$ with the peak at $\iota=1.37$, because a rescaling only moves the crossover.

**A second flaw: the phase grid.** The shipped grid is `np.linspace(0, 2π, n_Phi)`, which includes both endpoints, so phase $0$ and $2\pi$ are sampled twice and the cos/sin projections are not exactly orthogonal.
Against the closed form, $\kappa$ on the shipped grid is off by a median $3.7\%$ (99th percentile $\approx100\%$), while on `endpoint=False` it agrees to a median $3\times10^{-10}$.
This is a separate flaw from the unit dependence and it affects every Jacobian `curriculum.py` computes as shipped; its effect on the fitted curve is modest (raw $R$, seed 42: edge-on $0.128$ and peak $0.73$ on the periodic grid against $0.142$ and $0.77$ shipped).
The unit conclusion holds on both grids.

**What is not shown.**
- *The log-$R$ curve is not strictly monotone.* It peaks at edge-on in every seed but has exactly one isolated decrease per seed, at a seed-dependent $\iota$ ($0.74$, $1.21$, $0.97$; sizes $0.043$, $0.40$, $0.14$), identical on both grids.
  A likely cause is a near-singular sky draw dominating the mean $\kappa$ at that $\iota$ (inferred, not checked); the same tail-dominated mean would also explain the sampling sensitivity of the edge-on value in §3.8.
- *The true weight is not known to be monotonic.* The $\log R$ curve is far more edge-concentrated than $\sin^2\iota$ ($w\approx0.06$ against $0.50$ at $\iota\approx0.8$), and no other dimensionless normalisation was compared, so no replacement weight was derived.
- *Scope.* Toy detector model and one fixed reference $(\varphi_c,\psi)$ only; the real generator was not used.

**Consequence.** Training used $\sin^2\iota$ throughout, so no trained model changes.
Its justification changes from "the dip may be real" to "the fitted curve's shape is set by an arbitrary scale and no scale-free replacement has been derived".
The earlier quick run (`curriculum_dip_20261101_113235`, 50 draws, 40 points) is superseded by the full-resolution run above.
The investigation is in `NOTES.md`'s 2026-11-01 11:35 and 12:05 entries.

## 4. The dataset's inclination prior, and the inclination control head's behavior

### 4.1 $\iota$ is drawn uniform over $[0,2\pi)$; only $\cos\iota$ ever matters physically

$\iota$ is drawn $\mathrm{Uniform}(0,2\pi)$ in this dataset (`004_methods.tex`'s population table; generator `ml-gw-search/mlgwsc-1/gen.py:201`, `angles = np_gen.uniform(0., 2*np.pi, 3)` for `coa_phase`/`inclination`/`polarization_angle` together, matching `heads_spec.py:99-100`'s `PERIODIC, period=2π` declaration).
Every piece of machinery that trains on $\iota$ — the curriculum weight $w(\iota)=\sin^2\iota$, the analytic $k_1(\iota)=(1+\cos^2\iota)/2$/$k_2(\iota)=\cos\iota$ coefficients (§3.2/§3.3), the prereq sweep, the combo_A/combo_B construction — depends on $\iota$ only through $\cos\iota$, never on $\iota$ itself: $\cos(\cdot)$ is $2\pi$-periodic and even, so $\mathrm{Uniform}(0,2\pi)$ and $\mathrm{Uniform}(0,\pi)$ push forward to the identical $\cos\iota$ distribution.

Confirmed directly against the real generator, not the toy model: `pycbc.waveform.get_td_waveform(approximant='IMRPhenomD', ...)` gives bit-identical $h_+$/$h_\times$ at $\iota$ and $2\pi-\iota$ (`ml-gw-search`'s own `pycbc==2.9.0` venv, max difference $\approx10^{-34}$ against a signal scale of $\approx10^{-19}$) — the exact $\iota\leftrightarrow2\pi-\iota$ waveform degeneracy, universal for a non-precessing, dominant-$(2,2)$-mode-only signal (this dataset's generation, `004_methods.tex:5`), not a toy-model artifact.

### 4.2 This population over-represents face-on, not edge-on, relative to a truly isotropic one

For a truly isotropic 3D orbital orientation, $\cos\iota$ is uniform on $[-1,1]$, giving $\iota$'s own density $p(\iota)=\tfrac{1}{2}\sin\iota$ — zero at the poles (face-on), peaked at $\iota=\pi/2$ (edge-on).
This dataset's flat draw gives the opposite skew: `003_prereq_study.tex:27`'s population-balance numbers (28.7% face-on at $|\cos\iota|>0.9$, 32.7% edge-on at $|\cos\iota|<0.5$) compare to 10%/50% under true isotropy — roughly 3× the isotropic face-on fraction, under two-thirds the isotropic edge-on fraction.
`004_methods.tex` states this directly.

Face-on is where the $\varphi_c/\psi$ degeneracy is strongest (§3.5's preference ratio peaks $\approx1.6\times$ there); edge-on is where it's weakest.
So this skew could in principle nudge a *pooled* statistic — one averaged across the whole population, e.g. `006_results.tex`'s headline circular-loss numbers ($\comboA=0.9999$, $\comboB=0.9895$) — mildly toward looking like a null, by weighting more hard-to-recover cases into the average.
It cannot explain the null result itself: the inclination-band stratification (`\S\ref{sec:phicpsi:inclination}`) measures recovery *within* each band separately, so the population mix has no channel through which to act on it, and the edge-on band shows no recovery in isolation either.
This is a real limit on astrophysical realism (external validity), not evidence the null is a sampling artifact.

### 4.3 The inclination control head shows partial mode collapse, not a small real signal or a clean noise floor

Inclination is used as a same-model noise-floor calibration for judging $\varphi_c/\psi$'s own band-to-band deviations.
It is neither a clean noise floor nor a genuinely recoverable signal.
A predicted-vs-true scatter (`inclination_output/inclination_scatter_20260923_132228.{png,pdf}`) shows no diagonal trend toward either the true value or the exact $\iota\leftrightarrow2\pi-\iota$ mirror value (§4.1) in any of the four models.
Instead, predictions cluster into a handful of preferred angles largely independent of the true value — partial mode collapse, quantified by this head's own circular resultant ($\text{circ}_r=0.32$–$0.60$ across models: `poc_a` 0.603, `poc_b` 0.534, `tcn` 0.432, `cnn_attention` 0.317), well short of the $\text{circ}_r>0.9$ full-collapse grade used for $\varphi_c$/$\psi$ elsewhere, but far above the $\approx0$ that either clean noise or genuine recovery would give.
The ranking tracks each run's own $\varphi_c$/$\psi$ collapse severity: `poc_a` ($\psi$ COLLAPSE-graded) and `poc_b` (COLLAPSE-graded on both heads) show the highest inclination $\text{circ}_r$, `tcn`/`cnn_attention` (not COLLAPSE-graded on either head) the lowest.
`poc_a` and `tcn` are one configuration (§4.4), so this is a property of the run and its training dynamics, not of the architecture — consistent with a shared training-dynamics cause across a run's periodic heads, not head-specific recoverable physics.

This does not threaten the paper's headline $\varphi_c$/$\psi$ null.
That result rests on four methods measured directly on $\varphi_c$/$\psi$'s own predictions — collapse/histogram inspection, the gradient-chain trace (run on `poc_b` only, §5.6), the label-permutation bootstrap, and the SNR/inclination-band stratification — none of which consume inclination's own recoverability.
Inclination's role is always secondary/interpretive, and `008_discussion.tex`'s threats-to-validity list already reads §6.7 as descriptive rather than a formal calibration, independent of this finding.

The investigative trail behind §4.1–4.3 (the backwards over-representation claim, the wrong-support table, the pycbc verification steps, the Monte Carlo hypothesis that didn't survive contact with the actual scatter, and the discovery that the paper's prior "verified against scatter plots" claim had no artifact behind it) is recorded in `NOTES.md`'s 2026-09-23 "Paper-review correction pass" entry, not here — this section states what's currently true and why, not how it was found.

### 4.4 `poc_a` and `tcn` are one configuration

Added 2026-12-07 10:45 +05:00.
`config_tcn.yaml` and `config_baseline.yaml` differ only in `name` and `run_dir` (**verified**: `diff` of the two files).
Both go through the same baseline-mode trainer path with the same seven heads, and `transforms.json` has the same hash in all four analysed runs (**verified**).
So the Round-1 plain `tcn` run and `poc_a` are two training runs of one configuration, and the seven Round-1 runs are six distinct configurations.
Their roles differ: `poc_a` is the registered control for `poc_b`, and `tcn` is the screen entry for its trunk (**verified**, `redo_procedure.md` line 57).
The two runs differ visibly: ψ `circ_r` 0.966 vs. 0.629 (COLLAPSE vs. ~) and φ_c `circ_r` 0.532 vs. 0.836 (both XX), in opposite directions (**verified**, `analysis_output/analysis_report_20261019_125442.md`).
The cause is **assumed** to be nondeterminism (`deterministic_ops: false`) or data order, since both used seed 42; it was not checked.
Two consequences are worth remembering.
First, collapse grades distinguish runs, not architectures, so reading "the `tcn` trunk collapses on ψ and the attention trunk does not" off the headline table would be wrong.
Second, dropping `tcn` as a duplicate would shrink the bootstrap's Bonferroni family from 12 to 9 tests and move the threshold from 0.00417 to 0.00556, which would let `poc_b`'s ι (p = 0.0052) survive (**inferred**, from the p-values in `bootstrap_output/bootstrap_ang_mae_20260916_113955.md`).
Both runs are therefore kept and counted as one configuration.

## 5. The diagnostics: positive controls and verification on trained checkpoints

### 5.1 What the sky-position head is, and how it is counted

`sky_position` is one head, not two: `heads_spec.py` declares it as a 3-dimensional unit-vector head (`SPHERICAL_UNIT_VECTOR`, `dim=3`, von Mises–Fisher loss) built from two dataset columns, declination and right ascension (`columns=(declination, ra)`).
That is why `002_problem-formulation.tex` counts **eight parameters in seven heads**: the ten-parameter description minus mass ratio and injection time leaves eight, and declination and RA share the sky head.
It sits in every redo config's `heads:` list and trains through the same trunk and uncertainty weighting as every other head, so "control head" is accurate as a description of the setup.
Whether it works as a *positive* control is a separate question (§5.3).

### 5.2 The metric: great-circle separation, and its null

The meaningful sky error is the great-circle angle between the true and predicted directions, $\arccos(\hat{\mathbf{n}}_\text{true}\cdot\hat{\mathbf{n}}_\text{pred})$, not separate errors in declination and RA (per-axis RA error is misleading near the poles).
The canonical implementation is `gwml.data.sky_transform.angular_separation`, fed by `radec_to_unit_vector(ra, dec)`.
Its argument order is $(\text{ra},\text{dec})$, while the stored arrays are columns $(\text{dec},\text{ra})$, so callers index `[:, 1]` for RA and `[:, 0]` for declination.
The null is $\approx90^\circ$: the mean separation between any fixed direction and a uniformly random one on the sphere.

### 5.3 What the controls actually show

The chirp-mass, merger-time and SNR heads are the healthy positive controls: validation $R^2$ of $0.921$–$0.961$, $0.901$–$0.921$ and $0.749$–$0.794$ across the four models.
Sky position is weak: mean separations of $86.7^\circ$ (`poc_a`), $87.0^\circ$ (`poc_b`), $87.1^\circ$ (`tcn`) and $77.5^\circ$ (`cnn_attention`) against the $\approx90^\circ$ null.
Only `cnn_attention` clears the materiality floor, which is the partial skill of `006_results.tex` §6.8; the other three are significant but sub-floor.
So sky position cannot calibrate "what the network can extract from strain when information is present" the way the three scalar controls do, and the φc/ψ null does not lean on it.

### 5.4 A shape pitfall in `analyse_predictions.py`

After `transforms.inverse` and `physical_targets`, a sky array is `(N, 2)` in $(\text{dec},\text{ra})$ radians, not `(N, 3)` unit vectors.
Taking `np.sum(true * pred, axis=-1)` on those arrays multiplies declination by declination and RA by RA, a number that is usually far above 1; after clipping to $[-1,1]$ and `arccos`, it reads as $0^\circ$.
That produced a median error of exactly $0.0^\circ$ for every model and a "$4.4^\circ$–$10.3^\circ$ mean error" that no independent script reproduced.
The script now converts to unit vectors first and uses `angular_separation`; the report run on all 5,000 validation samples agrees with `bootstrap_sky_separation.py` to two decimals.
The general lesson is to be suspicious of a localization metric whose median is exactly zero, and to cross-check any control number against a second script that uses the shared helper.

The investigation behind this (how the discrepancy was noticed, the original experiment's copy of the same bug, the 2,000- vs 5,000-sample reruns) is recorded in `NOTES.md`'s 2026-10-19 entries, not here.

### 5.5 The label audit: what "labels are clean" rests on

Added 2026-12-13 23:45 +05:00.
The question is whether the pipeline itself feeds the network near-constant angles, which would explain a constant prediction with no physics involved.
Check 1 of `diagnostic_checks.py` loads both splits and reports the circular resultant $\bar R$ of each angle, before and after `TargetTransforms`.
For $\varphi_c$, $\psi$ and $\iota$ the largest value is $0.0128$ ($\psi$, validation), and no histogram bin holds more than $5.9\%$ of the samples against $5\%$ for uniform (**verified**, `diagnostic_output/true_label_stats.csv`).
Right ascension is not in that table.
Its $\bar R$ ($0.0013$ training, $0.0086$ validation) appears only in the titles of `diagnostic_output/true_label_distributions.png` (**verified**, figure inspected).

Three panels of that figure show only part of the data (**verified**, `_plot_true_labels` and the dataset values).
The histogram ranges are $[0,\pi]$ for declination, $\iota$ and $\psi$, but declination spans $[-\pi/2,\pi/2]$ and the stored $\iota$ and $\psi$ span $[0,2\pi)$, so about half the samples fall outside each axis.
The $\bar R$ in the $\iota$ and $\psi$ titles uses every sample.
The declination title ($0.34$) is meaningless, because declination is not periodic.
The sky itself is isotropic: $\sin\delta$ has mean $0.002$ and standard deviation $0.575$ on the training split against $0$ and $0.577$ for a uniform sphere, which is why the $\approx90^\circ$ null of §5.2 holds (**verified**, `combined_repackaged.hdf`).

### 5.6 The gradient evidence: what ran, and on which model

Added 2026-12-13 23:45 +05:00.
The claim is that the training signal reaches the angular heads through the combination construction, so the collapse is not a wiring bug.
Three checks in `diagnostic_checks.py` bear on it, and they do not cover the same models.

| Check | What it does | Models |
|---|---|---|
| 2, loss wiring | builds each trainer from its config and lists the registered losses and log-variances; loads no weights | all four |
| 4, gradient routing | one optimizer step on the $\varphi_c$/$\psi$ head weights and the combo log-variances | `poc_b` only |
| 6, gradient chain | gradient norm of the loss at each stage from the combo vectors back to the raw head outputs | `poc_b` only |

Both gradient checks hardcode `config_poc.yaml` (**verified**, source), so "gradient trace" always means `poc_b`.
The other three runs train through `_baseline_total_loss`, which was not traced on a trained checkpoint.
That their training signal is connected is **inferred** from indirect evidence, chiefly `cnn_attention`'s training circular loss falling to about $0.55$ on these two heads.

The chain, from `diagnostic_output/diagnostic_checks_20260916_113913.log` (**verified**):

| Gradient with respect to | Norm |
|---|---|
| `combo_A_pred` / `combo_B_pred` | 0.425 / 0.356 |
| $\mathbf z_{2\varphi_c}$, after `double_angle` | 0.375 |
| $\mathbf z_{\varphi_c}$ / $\mathbf z_\psi$, after normalization | 0.750 / 0.504 |
| raw $\varphi_c$ / $\psi$ head outputs | 0.570 / 0.514 |
| raw inclination head output | 0.728 |

In Check 4 the gradient norms on the two heads' kernels were $0.83$ and $1.11$, and both heads' weights moved after the step (**verified**, same log).

### 5.7 What the gradient checks do not show

Added 2026-12-13 23:45 +05:00.
They show that gradient is non-zero at every stage, which rules out a disconnected path, and nothing stronger.

- **One checkpoint.** Both use `best.weights.h5`, the lowest-`val_loss` epoch, which for `poc_b` is epoch 61 of 80 (**inferred** from the local `history.csv`). Nothing is known about early training.
- **Small batch.** Check 6 uses 8 validation samples.
- **The magnitude penalty is left out.** Check 6 rebuilds the loss by hand and omits `_magnitude_penalty`, so its raw-output norms are not the training gradient exactly (**verified**, source).
- **No positive control in the chain.** The comparison is with the inclination head, which is itself partly collapsed (§4.3), so it is a size reference and not a healthy baseline.
- **The one-step prediction changes are not a comparison of heads.** Only the $\varphi_c$/$\psi$ head weights and the combo log-variances are updated, so the `mchirp` head is never stepped. Its small change ($3.3\times10^{-4}$, against $1.6\times10^{-2}$ for $\varphi_c$) most likely comes from the batch-norm statistics that the training-mode forward pass updates (**inferred**: the trunk has `BatchNormalization`). The ratio between them says nothing about which head the loss can move.
- **Connected is not learning.** The three samples printed by Check 6 have nearly the same $\text{combo}_A$ prediction ($\approx(0.995, 0.10)$) against very different true values, which is the collapse seen from inside the loss.

### 5.8 Why the baseline trainers list a Huber loss for $\varphi_c$ and $\psi$

Added 2026-12-13 23:45 +05:00.
Check 2's output lists `huber_loss` under `coa_phase` and `polarization_angle` for the three baseline-mode runs, and its own hint calls that a fault.
It is not one.
The parent trainer registers a loss for every head, but `_baseline_total_loss` computes the circular loss for these two heads directly, and `_other_heads_loss` skips them (**verified**, `trainer.py`).
The registered Huber entries are never called.
`poc` mode deletes them in `_patch_log_vars`, which is why `poc_b`'s list looks different.

---

# Deferred

## P.1 $\pi/4$ / $3\pi/4$ reference-point plot annotations (removed 2026-09-22 11:20)

This describes a plot element that existed when this doc was first written and no longer does — kept for the record, not as a description of the current figure.
See Active §3.6 for what's still true (the underlying bootstrap computation and its numbers, which are unaffected by this).

`_plot_ratio_vs_iota` used to also take `results_by_sign` as a second argument and draw, on each panel, a dotted vertical line at the panel's reference $\iota$ plus a `matplotlib` `annotate()` call with a gray arrow, reading e.g. "$\iota=\pi/4$: $1.17\times$ ($\text{combo}_B$)" on the left panel and "$\iota=3\pi/4$: $1.19\times$ ($\text{combo}_A$)" on the right.
The dotted line itself carried no statistical meaning — it was purely a visual anchor pointing at the x-position the annotation text referred to, unlike the $y=1.0$ dashed line (which is the actual null reference).
The annotated ratio was not the sweep curve's own value at that $x$; it was the separately-bootstrapped reference-point number from §3.6, placed at that $x$-coordinate for the reader's convenience.

This was removed by editing `_plot_ratio_vs_iota` down to a single argument (`sweep_results`) and deleting the `axvline`/`annotate` calls on both panels.
If the annotation is ever wanted back on the figure, the reference numbers to draw it from are still computed and available via `results_by_sign` inside `_check_sign_combination` (§3.6) — nothing needs to be recomputed, only re-plotted.

## P.2 $y=1.0$ "no preference" line, legend, $y$-axis floor, and subtitle arrows (removed 2026-09-22 11:42)

Same status as §P.1: describes a plot presentation that existed earlier in this doc's own life and no longer does, kept for the record.
This was the second, separate round of simplification (after §P.1's), done deliberately so the figure needs no further editing before going into the paper — see Active §3.7 for the resulting bare figure.

Before this round, `_plot_ratio_vs_iota` also had, on each panel:

- `ax.axhline(y=1.0, color="k", linestyle="--", alpha=0.75, label="no preference (1.0)")` — the dashed horizontal floor line (§3.5's mathematical/physical null, see the original explanation preserved here: dividing $\max(\text{mean}_A,\text{mean}_B)$ by $\min(\text{mean}_A,\text{mean}_B)$ can never go below 1, and $\text{mean}_A=\text{mean}_B$ is also the actual physical expectation at exact edge-on).
- `ax.legend(loc=...)` — a legend box, whose only entry was that line's `"no preference (1.0)"` label.
- `ax.set_ylim(0.9, None)` — a fixed lower $y$-limit, so the floor line always had headroom below it.
- Two-line titles with a reading-direction subtitle, e.g. `"cos ι > 0 \n(face-on ← ι=0,  ι=π/2 → edge-on)"`, instead of the current bare `r"$\cos\iota > 0$"`.
- Plain-text axis labels (`"ι [rad]"`, `"correlation ratio (well / poorly)"`) instead of the current LaTeX (`r"$\iota$ [rad]"`, `"Correlation ratio"`).

All of this was cut in the same pass, along with switching the function's `matplotlib` import from a function-local `matplotlib.use("Agg")` block to a module-level `import matplotlib.pyplot as plt`, and switching `save_fig`'s DPI from a hardcoded `300` to `SAVE_DPI` imported from `gwml.evaluation.plot_style` (`prereq_checks.py:39`) — a move toward the shared project plotting-style convention rather than a per-script constant.
The floor/null value itself is unchanged (§3.5); only its visual presentation on this specific figure is gone.

---

# Tooling

## T.1 The paper's notation-macro convention, and two `\ensuremath` pitfalls found while extending it

`../gw_research_paper/000_preamble.tex` centralizes every repeated math symbol, diagnostic-statistic name, and model/trunk identifier into one `\newcommand`, precisely so the paper can't drift into two spellings of the same thing across files the way it already had once: `combo \textbf{A}` in `003_prereq_study.tex` prose vs. `$\text{combo}_A$` in `004`/`005`/`006`'s math mode; `MAE_angular` (formally defined) vs. `ang_MAE` (used in `006`'s table); `cnn_attention` (prose) vs. `cnn_attn` (bare table cells).
Current inventory: `\comboA`/`\comboB`/`\comboAFull`/`\comboBFull` (via a shared `\combo{}` helper), `\circr`, `\stdratio`, `\MAEang`, `\Lcirc`, `\Lmag`, and `\pocA`/`\pocB`/`\Tcn`/`\cnnAttn`/`\cnnBaseline`/`\inceptionTime`/`\resnetOneD`.
The model-identifier macros mirror `../model_labels.py`'s `MODEL_LABELS` dict on the Python side — itself created to deduplicate a `model_label_dict` that had been hand-copied (and had already started drifting in trailing-comma style) between `diagnostic_checks.py` and `plot_certified_memorization.py` — so the same canonical name and casing is used whether a model is named in paper prose, a table cell, or a figure title.

Two of these decisions are worth recording because they reversed mid-stream, not because the final answer was obvious:

- **`std_ratio` vs. `\sigma_\text{head,target}`:** `002_problem-formulation.tex` formally defines `\sigma_\text{head,target}`, but `006`/`007`/`008`/`010` (6 occurrences) call the same diagnostic `std_ratio` and never use the `\sigma` symbol. Canonicalized on `std_ratio`, since that's the literal diagnostic-script/CSV column name (traceability to the artifact wins over the formal symbol); `002` keeps its `\sigma_\text{head,target}` definition but now notes it's "called `std_ratio` from §prereg onward."
- **Model-identifier rendering:** `\pocA`/`\Tcn`/etc. were first defined as `\texttt{poc\_a}` etc. — the literal lowercase code identifier, for direct grep-traceability to the actual config name. Later switched, on request, to render `model_labels.py`'s pretty display string instead (`POC_A`, `CNN$_\text{baseline}$`, `InceptionTime`, ...), so prose/tables read identically to figure titles/legends — at the direct cost of that `\texttt{poc\_a}` traceability. Both were reasonable; the paper currently uses the second.

### T.1.1 Two `\ensuremath` rules

1. **`\ensuremath` must be the only thing that ever inserts a `$`.** Hand-writing a literal `$...$` inside an `\ensuremath{...}` argument breaks math-mode tracking — the hand-written `$` toggles whatever mode `\ensuremath` already opened rather than adding "more math," which can silently corrupt otherwise-correct LaTeX into a cascading `! Missing $ inserted.` failure several tokens later. Wrap the whole expression in one `\ensuremath` call instead of nesting a raw `$...$` inside it.
2. **A bare multi-letter word inside math mode renders as italicized, implicitly-multiplied single letters, not the word** — `combo` without `\text{}` becomes five separate math-italic variables, *c·o·m·b·o*, silently, with no compile error to flag it. Same root cause as the original combo-A/B typography inconsistency that motivated this whole macro effort (§3.4) — exactly why `\circr`, `\stdratio`, `\Lcirc`, `\Lmag` all wrap their word parts in `\text{}`.

Minor, not a bug: nesting `\ensuremath` inside another macro that already calls `\ensuremath` is harmless (it checks `\ifmmode` and no-ops when already in math mode) but pointless, since that's the one thing `\ensuremath` already exists to decide.

The two bugs that taught these rules (the exact broken macro definitions, the token-by-token trace of why each one failed, and the actual `pdflatex` error output) are recorded in `NOTES.md`'s 2026-09-23 tooling entry, not here.
