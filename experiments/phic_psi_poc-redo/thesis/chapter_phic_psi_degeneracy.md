# Recovering Coalescence Phase and Polarization Angle from Gravitational-Wave Strain

<!-- GENERATED from chapter_phic_psi_degeneracy.tex by scripts/chapter_tex_to_md.py. Edit the .tex and rerun. -->

For the dominant quadrupole mode of a compact-binary signal, the coalescence phase φ_c and the polarization angle ψ enter the strain almost entirely through one combination, 2φ_c+2ψ or 2φ_c−2ψ, chosen by the sign of cos ι.
We ask whether regression networks can recover these angles, or this combination, from simulated two-detector strain at signal-to-noise ratios of 7 to 15.
The individual angles cannot be recovered: exact symmetries of the strain fix the average error of any estimator at the random-guessing value.
The combination can: importance sampling of the posterior gives a best achievable error of 0.890±0.023 rad, against 1.571 rad for guessing.
The networks do not reach it.
A first campaign stayed at chance, but it was trained with the two combinations assigned the wrong way round, an error we found and report here.
A pre-registered retrain with the correct assignment also stayed at chance, but its positive control, the phase of the signal in one detector, was recovered in only one run of six, so that null is not informative.
When the noise was drawn afresh in every epoch, an exploratory step, a convolution-transformer network recovered this phase in all three seeds (0.97–1.00 rad, with 0.603 rad achievable), but still did not recover the combination.
This network can therefore learn to read the phase when trained on it directly, but we did not test whether the runs trained on the combination read it.
A second network, a temporal convolutional network, did not read the phase reliably, so its null remains uninformative.
We also show that a numeric check on output health can pass on a collapsed network, and that a null result of this kind needs both a bound on what is achievable and a control of the same type as the target.

## 1. Introduction

Since the first direct detection of gravitational waves from a binary black hole merger [@abbott2016gw150914], deep-learning approaches to gravitational-wave parameter estimation have matured rapidly, from early proof-of-concept classifiers [@george2018deep] to amortized neural posterior estimators that approach the accuracy of stochastic-sampling pipelines [@gabbard2022vitamin; @dax2021dingo] at a fraction of their latency.
Most of this progress has concentrated on parameters that imprint strongly on the observed strain, i.e., the chirp mass [@cutler1994gw], the merger time and signal-to-noise ratio [@allen2012findchirp], and the sky position [@fairhurst2009triangulation; @singer2016bayestar].

Two extrinsic parameters have received far less attention as direct regression targets: the orbital phase at coalescence, φ_c, and the polarization angle, ψ.
There is a physical reason for this neglect.
For the dominant quadrupole (ℓ=2, |m|=2) mode of a quasi-circular compact binary, the two polarization states are [@sathyaprakash2009physics]

h_+ ∝ (1+cos²ι)cos(2φ(t)+2φ_c),
h_× ∝ 2cos ιsin(2φ(t)+2φ_c),

and the detector response mixes them through antenna patterns that depend on 2ψ [@cutler1994gw; @sathyaprakash2009physics].
Both φ_c and ψ enter the strain doubled, so the analytically degenerate combination in the face-on limit (cos ι → ± 1) is 2φ_c ± 2ψ, with the sign set by the sign of cos ι.
Here φ_c is the generator's reference phase, defined at a gravitational-wave frequency of 20 Hz; we keep the usual name, coalescence phase.
In the face-on limit the signal becomes circularly polarized and depends on φ_c and ψ only through this single combination, so the individual angles are exactly unidentifiable there, and only partially disentangled as the inclination moves toward edge-on.
Bayesian samplers absorb this structure into broad, multimodal joint posteriors [@veitch2010bayesian; @aasi2013pe; @veitch2015lalinference; @ashton2019bilby]; a point-estimate regression network has no such option.

This chapter asks the question:

> Can a deep neural network recover φ_c and ψ from strain alone, either individually or through the combinations 2φ_c±2ψ?

The answer has three parts.

- The individual angles cannot be recovered from the strain by any method, because the strain has exact symmetries that leave them ambiguous (§3.1).
- The combination can be recovered in principle: the best achievable error is 0.890 rad, against 1.571 rad for guessing (§3.3).
- The regression networks tested here do not recover it, although one of them learns to read the phase of the signal when trained on it directly (§8).

The null result on the combination is therefore a statement about these networks and this training set, not about the data.

The work was done in two campaigns.
The first screened five trunk architectures and analysed four runs on two of them in full.
It was trained with the two combinations assigned the wrong way round, which we found only afterwards.
We report it because its checks and its failures shaped the second campaign, a pre-registered retrain with the corrected assignment and a phase control.

The chapter is organized as follows.
Section 2 formalizes the problem and the circular-regression framework.
Section 3 derives which combination the strain depends on, explains how the first campaign came to use the opposite assignment, and computes the best achievable error.
Section 4 details the datasets, architectures, losses, and training protocol, including how the combinations are built and two choices made for training stability (a linear activation on the periodic heads and an explicit magnitude penalty).
Section 5 checks the labels, the gradient path, and the control heads on trained checkpoints.
Section 6 presents the first campaign and its checks.
Section 7 describes the pre-registered magnitude-penalty retune and its outcome.
Section 8 presents the corrected retrain.
Section 9 discusses interpretation, limitations, and future work; Section 10 concludes.

## 2. Problem Formulation

### 2.1 Targets and the degeneracy hypothesis

We consider a ten-parameter description of a compact binary coalescence signal injected into two-detector noise: chirp mass M, mass ratio q, inclination ι, coalescence phase φ_c, polarization angle ψ, declination, right ascension, injection time, merger time within the analysis window, and network signal-to-noise ratio.
Eight of these are used as supervised regression targets, in seven heads since declination and right ascension share one sky-position head (mass ratio and injection time are excluded; §4.1).
The scientific targets are φ_c ∈ [0, 2π) with a period 2π, and ψ with a period of π (it is drawn from [0,2π), but the strain repeats after π).
Inclination, chirp mass, merger time, SNR, and sky position are retained as *control heads*: parameters trained through the identical pipeline whose success or failure calibrates what the network can extract from strain when information is present.

The initial hypothesis of this study was that *φ_c and ψ carry no strain-only recoverable signal for this population, in this architecture and loss family*.
For the individual angles this follows from the symmetries of the strain and needs no network to test it (§3.1).
The question that does need a test is whether a network recovers the combination.
In the face-on limit the likelihood constrains only the combination 2φ_c ± 2ψ and leaves the orthogonal direction unconstrained; away from face-on the two angles separate only partially.
The experimental design is motivated by the possibility that the sum and difference combinations are well-conditioned even though φ_c and ψ are not.
Face-on systems constrain 2φ_c ± 2ψ (sign by cos ι), so a network parameterized in combination space might learn the recoverable structure that a naive per-angle parameterization misses.
Such a network is trained with a curriculum that weights each combination by how well the current inclination constrains it, quantified by the condition number of the local (φ_c,ψ)→(R,δ) Jacobian.
That number diverges at face-on and is finite away from it; the measured curve, and the simpler weight used in training, are described below.

### 2.2 Circular regression framework

Periodic targets are regressed on the unit circle [@mardia2000circular].
An angle θ with period T is encoded as the two-vector u(θ) = (sin(2πθ/T), cos(2πθ/T)), so the ψ head, with T=π, physically encodes 2ψ.
Each periodic head outputs a raw two-vector v∈R², projected onto the unit circle by a normalization layer, û = v/sqrt(max(‖v‖²,ε)), ε=10⁻⁸, and trained with the cosine (circular) loss L_circ = 1 − û_pred·u_true = 1−cos Δθ.
The clamp acts on the squared norm for a stable gradient (at v=0), rather than a floor on ‖v‖ itself.

For uniformly distributed targets and any fixed prediction, the expected circular loss is exactly 1 for the heads trained with it. This includes the individual angles of φ_c and ψ.
The expected wrap-aware angular mean absolute error (MAE_ang) is T/4 for every periodic head.
The circular loss of the ψ head is computed on the doubled angle 2ψ, whereas MAE_ang is measured in ψ itself, with residuals wrapped by the head's period π.
The inclination head is not trained with the circular loss (see below).
These values are the null baselines against which every result in this chapter is judged.

Training does not take the curriculum weight from the measured condition number.
It uses the analytically motivated w(ι)=sin²ι instead, which rises steadily from face-on to edge-on and commits only to the one fact that is certain, exact degeneracy at face-on.
The curve fitted from the empirical Jacobian sweep, and why it was not used, are covered in §3.
The weight multiplies only the poorly-constrained combination; the well-constrained one keeps weight 1, and the two roles swap when cos ι<0.

Two diagnostic statistics recur throughout the chapter.

The first, circ_r, detects mode collapse in a periodic head.
It is the length of the average of the predicted unit vectors, circ_r = ‖mean(û)‖, and lies between 0 and 1.
A value near 1 means the head predicts almost the same angle for every input.
A value near 0 is weaker evidence: it occurs when predictions are spread evenly around the circle, but also when they cluster at two opposite angles, so a low circ_r does not rule out collapse.

The second, σ_head,target, checks the size of a head's raw outputs.
It is the standard deviation of the raw outputs divided by the standard deviation of the encoded targets, with both vector components pooled together.
When the predictions are spread around the circle it equals their raw vector length, so a healthy head lies in the band [0.5, 2.0], and values far outside it mean the raw output has shrunk or grown too large.
From §7 onward we call it STD_ratio, the name used in the diagnostic scripts and their output files.

The remaining heads use other losses.
The scalar heads (chirp mass, merger time and SNR) use a Huber loss on transformed targets, and the sky-position head uses a closed-form von Mises–Fisher negative log-likelihood on the unit sphere [@fisher1953dispersion].
The inclination head is an exception to this split.
It keeps the periodic two-vector encoding, but is trained with a Huber loss on the raw output vector, with no normalization and no circular loss anywhere in its path.
All heads share a single trunk and are combined by learned homoscedastic uncertainty weighting [@kendall2018multi].

## 3. Prerequisite Study

### 3.1 Which combination the strain depends on

For the dominant quadrupole mode, the strain in one detector is the sum of two terms.
One rotates with 2φ_c+2ψ and has an amplitude proportional to (1+cos ι)²; the other rotates with 2φ_c−2ψ and has an amplitude proportional to (1−cos ι)².
The strain therefore depends mainly on combo_A (2φ_c + 2ψ) for cos ι>0 and on combo_B (2φ_c − 2ψ) for cos ι<0.
At face-on only one term survives, and at edge-on the two are equal.

We measure this dependence by turning one combination through a full circle while holding the other fixed.
With s_v the strain at step v and s̄ its mean over the circle, the spread is

S = sqrt((⟨‖s_v-s̄‖²⟩_v)/(⟨‖s_v‖²⟩_v)) .

It is 0 when the strain ignores the combination and 1 when all of the strain power follows it.
We computed it in three ways: from the closed form above, from a toy detector-response model with 200 random sky positions, and from the waveform generator used for the dataset (IMRPhenomD in both detectors, six sky positions).
The toy model agrees with the closed form to machine precision, and the generator agrees to within 2.4×10⁻⁵.
Figure 1 shows the result: combo_A dominates at every tested cos ι>0 and combo_B at every tested cos ι<0.

> **Figure 1.** Dependence of the strain on 2φ_c+2ψ and 2φ_c−2ψ as a function of inclination. Lines: closed form. Markers: the waveform generator used for the dataset. The two curves cross at edge-on (vertical line).
> File: `combo_sweep_20261224_211742.pdf`.

The same symmetry limits the individual angles.
The strain is unchanged under φ_c→φ_c+π, and under (φ_c,ψ)→(φ_c+π/2,ψ+π/2); on the generator, both hold to a relative change below 10⁻¹⁴.
For any strain, φ_c and φ_c+π are thus equally likely, and the errors of any estimate with respect to the two add up to π.
The average angular error on φ_c is then exactly π/2, the guessing value, for every estimator and at any signal-to-noise ratio.
The same argument gives exactly π/4 for ψ.
A network that scores at chance on the individual angles therefore shows nothing about the network; only the combination is a test.

### 3.2 The assignment used in the first campaign

A simpler sweep, run before the first campaign, had reached the opposite assignment, combo_B for cos ι>0.
It scored each combination by the correlation between the swept value and the signal's amplitude and phase.
A correlation does not measure how large a change is, and close to face-on it ranked a phase change of 2.8×10⁻⁷ rad above one of 1.8 rad.
Close to face-on it preferred the wrong combination by a factor of up to 1.65.
The first campaign, including `poc_b`, was trained with this inverted assignment.
The assignment above was derived afterwards and is the one used in the corrected retrain.

### 3.3 How well the combination can be recovered

A network can only be judged against what the data allow, so we computed the achievable error directly.
For the first 1,000 validation events we evaluated the posterior of the observable combination by importance sampling, using the dataset's own waveform family, priors, and measured noise spectrum, with masses, sky position, inclination, and merger time all unknown.
The estimate for each event is the direction of the posterior mean of the unit vector, which is optimal for the circular loss that the networks are trained with.
An estimator tuned to the angular MAE itself could only do better, so the errors below are, if anything, too large.
The combination scored for each event is the one its true cos ι selects, for this estimate and for the networks alike.
The resulting angular MAE is 0.890±0.023 rad, against π/2≈1.571 rad for guessing.
It falls to 0.538±0.019 rad when the masses are known, and to 0.165±0.005 rad when the masses and sky position are both known.
The combination is therefore present in the strain at the signal-to-noise ratios studied here, and an estimator that stays at chance is missing information that is there.
This bound holds for the simulated population of this chapter, not for detector data in general.

### 3.4 Curriculum weight

A curriculum weight can also be fitted numerically, from the conditioning of the toy model.
It is zero at face-on, peaks at an intermediate inclination, and falls to 0.142 of its peak at edge-on.
Training does not use this fitted curve; it uses the simpler analytic weight w(ι)=1−cos²ι=sin²ι.
The physics above does not predict the fitted curve's drop at edge-on.
It only says the map is far from singular there, not what its condition number should be.
When the training weight was chosen, we could not tell whether the drop was a real feature or an artifact of the measurement, so we did not build it into the training signal.
A later check found that it is an artifact.
The weight comes from the condition number of a map whose two outputs, an amplitude and a phase, have different units.
Rescaling the amplitude changes the size of the drop and where the curve peaks, and with a dimensionless amplitude the drop disappears.
The fitted curve's shape is therefore set by an arbitrary scale, and it would under-weight edge-on samples, where the degeneracy is weakest, for no physical reason.
The check does not show what the true weight is, only that this one is unreliable near edge-on.
The analytic weight commits only to what is certain: zero weight at face-on, where the degeneracy is total.
From there it rises steadily toward edge-on.
In the population, 28.7% of events are close to face-on (|cos ι|>0.9) and 32.7% close to edge-on (|cos ι|<0.5).

## 4. Methods

### 4.1 Dataset

All experiments use a single pre-generated HDF5 dataset of simulated two-detector observations: 25,000 training and 5,000 validation samples, each a pair of 4,096 sample noisy strain series for the H1 and L1 detectors — a 2 s window at 2048 Hz — stacked as a (4096,2) input tensor.
All injections use the dominant quadrupole (ℓ=2, |m|=2) mode only (IMRPhenomD [@husa2016phenomd; @khan2016phenomd]), with no higher-order modes.
The signals and noise come from the generator that Zelenka, Brügmann, and Ohme wrote for their entry in the first machine-learning gravitational-wave search challenge [@schafer2023mlgwsc; @zelenka2023thesis], which is built on PyCBC [@pycbc]; we rescaled each signal to a chosen SNR.
In the generator's code, φ_c is passed to the waveform as LALSimulation's orbital reference phase, which is why it enters the dominant mode doubled.
The dataset file itself was not regenerated from a version-controlled script, so a reproducibility gap remains (§9.7).
Table 1 gives the marginal parameter distributions.

**Table 1.** Marginal parameter distributions for the injected population.

| Parameter | Support | Distribution |
|---|---|---|
| m_1 | [10, 50] M_⊙ | Uniform pair |
| m_2 | [10, 50] M_⊙ | Uniform pair |
| q=m_2/m_1 | [0.20, 1.00) | Derived |
| m_1≥ m_2 |  |  |
| M | [8.84, 43.45] M_⊙ | Derived |
| SNR | [7,15] | Uniform |
| φ_c | [0,2π) | Uniform |
| ψ | [0,2π) | Uniform |
| ι | [0,2π) | Uniform in ι |
| Right ascension | [0,2π) | Uniform |
| Declination | [−π/2,π/2] | cos weighted |

Component masses are drawn via two independent Uniform(10,50) M_⊙ values, sorted so m_1≥ m_2.
These drawn values were then used to derive both mass ratio and chirp mass.

The important parameter here is the inclination angle (ι).
The parameter distribution is uniform in itself, over-representing face-on systems and under-representing edge-on systems relative to a truly isotropic population.
All errors in this chapter, including the best achievable one (§3.3), therefore refer to this population and would change for an isotropic one.
The comparison between a network and the achievable error is not affected, because both are evaluated on validation events of the same dataset.
The strain is then fed to the model already whitened; targets are transformed per §2.2 on training-split statistics.

### 4.2 Trunk architectures

Five one-dimensional trunk architectures were screened, all mapping the (4096,2) input to a pooled feature vector shared by every head: a temporal convolutional network (`tcn`) with dilated residual blocks [@bai2018tcn] and a receptive field (8191 samples) wider than the 4096-sample window, a plain hierarchical CNN (`cnn_baseline`), a strided Convolution-Transformer network with learned attention pooling (`cnn_attention` [@vaswani2017attention]), a multi-scale-kernel network (`inception_time` [@fawaz2019inceptiontime]), and a residual network (`resnet1d` [@he2016resnet]).

These five were chosen as five distinct inductive-bias families, so that each represents a different hypothesis about how phase information might be encoded in the strain.
The screen comprised seven runs of six distinct configurations, the `tcn` trunk appearing in three of the runs (baseline, `poc_b`-style combination, and plain `tcn`); the baseline and plain `tcn` runs share one configuration.
All seven sat at the random-guessing level on φ_c and ψ in this screen (circular loss 0.99–1.02), so it could not discriminate between them.
Down-selection therefore used the positive controls instead: validation R² on chirp mass, merger time, and SNR.
`cnn_baseline` and `inception_time` (which did not learn merger time at all) were measurably weaker and `resnet1d` intermediate, while `tcn` and `cnn_attention` were carried forward (Table 2).
This selection used no numeric threshold.

The four runs analysed in the remainder of this chapter are `poc_a`, `poc_b`, `tcn`, and `cnn_attention`.
`poc_a` and `poc_b` are the registered control and primary pair on the `tcn` trunk; `tcn` and `cnn_attention` are the screen entries carried forward.
`poc_a` and `tcn` are the same configuration (baseline mode on the `tcn` trunk, identical heads, losses, and λ=0.01), trained as two separate runs.
The four runs therefore comprise three configurations on two trunks; the three dropped trunks are not part of any later analysis.
In what follows, “model” means one trained run.
This set was chosen with the help of preliminary experiments and confirmed on positive-control R² alone, not on the φ_c/ψ outcomes reported here.
`poc_a` has a registered role as the matched control for `poc_b`, and `tcn` was carried forward from the screen as its trunk's entry.
The two share one configuration and differ only in the run, so we count them as one configuration, not as two independent lines of evidence.
Dropping either after the fact would be an analysis choice made with the results in view, and it would change the multiple-comparison family and with it one reported verdict (§6.3).
Each head is a two-layer MLP (64 hidden units, ReLU) on the shared features, with a linear 2-unit output for periodic heads.
Periodic heads use this linear activation rather than the more common bounded (tanh) one: tanh saturates at random initialization on this architecture, and the unit-circle normalization layer (§2.2) already projects the raw output onto the circle, so a bounded activation is unnecessary and actively harmful here.

**Table 2.** Architecture screen: validation values at the final epoch (80) of each run. Runs above the inner rule were carried forward; those below were not analysed further. `poc_a`, `poc_b` and `tcn` use the TCN trunk, and `poc_a` and `tcn` are two runs of one configuration. §5.1 reports the control R² at each run's best-weights checkpoint.

| Run | R² M | R² t_merger | R² SNR | L_circ φ_c | L_circ ψ |
|---|---|---|---|---|---|
| `poc_a` | 0.961 | 0.916 | 0.787 | 1.018 | 1.001 |
| `poc_b` | 0.960 | 0.921 | 0.785 | 1.000† | 0.990† |
| `tcn` | 0.961 | 0.919 | 0.790 | 1.009 | 1.007 |
| `cnn_attention` | 0.922 | 0.904 | 0.720 | 1.001 | 1.009 |
|  |  |  |  |  |  |
| `resnet1d` | 0.897 | 0.870 | 0.757 | 1.007 | 1.004 |
| `inception_time` | 0.906 | 0.000 | 0.712 | 1.008 | 0.994 |
| `cnn_baseline` | 0.833 | 0.818 | 0.699 | 1.008 | 1.000 |

†Circular losses of the combination heads A and B, not of φ_c and ψ.

### 4.3 Head parametrization

The baseline mode uses independent circular-loss heads directly on φ_c and ψ, each with its own uncertainty weight.
The named configuration proof-of-concept A (`poc_a`) is baseline mode on the `tcn` trunk.
The `tcn` run uses the same configuration, and the two are kept under separate labels because they were trained and analysed separately.
`poc_b` (also on `tcn`) constructs the two combination heads explicitly rather than treating φ_c and ψ as independent outputs.
The φ_c head's unit vector, z_φ_c, is first passed through a `double_angle` operation, z_2φ_c = z_φ_c ⊗ z_φ_c
which turns a unit vector at angle φ_c into one at angle 2φ_c; the ψ head's own encoding already stores 2ψ internally (§2.2).
The two combination vectors are z_A = z_2φ_c⊗z_ψ (angle 2φ_c+2ψ) and z_B = z_2φ_c⊗z_ψ̄ (angle 2φ_c−2ψ).
The isotropic circular loss, sign-dependent per-sample curriculum weighting, and uncertainty-weighting scheme are fixed pipeline components, applied identically to every head.
The strain constrains combo_A where cos ι≥0 and combo_B where cos ι<0 (§3.1).
`poc_b` was trained with the opposite assignment, taken from the simpler sweep (§3.2), so it gave full weight to the combination that the strain does not constrain and the reduced weight sin²ι to the one that it does.

### 4.4 Magnitude penalty

The isotropic circular loss (§2.2) provides no restoring force on a periodic head's raw output magnitude ‖v‖: as ‖v‖ drifts during training, the unit-circle normalization layer's backward pass (division by ‖v‖) either crushes or explodes the angular gradient.
All configurations therefore add an explicit radial regularizer on the raw, pre-normalization periodic outputs, L_mag = λ · Σ mean[(‖v‖−1)²], in every configuration.
λ=0.01 for the main sweep (§6), retuned to 0.05 and 0.10 in §7.

### 4.5 Training protocol

Adam, with an initial learning rate 10⁻³, `ReduceLROnPlateau` (factor 0.5, patience 5), batch size 128, 80 epochs, seed 42, uncertainty weighting with log-variance clamp ±3, Huber δ=1.
The learning-rate floor is 10⁻⁶, except for `cnn_attention` and `cnn_baseline` in the first campaign, where it is 10⁻⁷; `resnet1d` also had five warm-up epochs.
The lower floor affected `cnn_attention` only in its last 13 epochs, when its learning rate fell below 10⁻⁶.
In every run the weights of at least one well-recovered scalar head reach the upper clamp (e³≈20) during training (Fig. 4), while those of the periodic heads that stay at chance end between 1 and 4.
This imbalance does not by itself prevent phase learning: the control target of §8 is learned under the same weighting.
Periodic epoch-10 checkpoints were saved throughout, not only best/final weights.

### 4.6 Evaluation

Point predictions are scored by wrap-aware angular MAE, circ_r, and, for scalar heads, MAE/R².
Statistical significance is assessed by a label-permutation bootstrap (N=10,000 shuffles), and population heterogeneity is probed by SNR-tercile and inclination-band stratification.
Two additional checks were added in response to a result for one architecture (§6.8) rather than planned in advance: a formal shuffle-null bootstrap and SNR-tercile stratification for the sky-position head's own angular separation.
An improvement over guessing below 0.10 rad is treated as too small to count as recovery, whatever its significance; this is the materiality floor used below.
The floor is 6% of the chance error for a target with period 2π and 13% for ψ, whose period is π.

## 5. Verifying the Training Machinery

### 5.1 Verification on trained checkpoints

We checked the labels, the gradient path, and the control heads on the trained checkpoints of the first campaign (λ=0.01).
True labels are clean (Fig. 3; circular resultant ≤ 0.013 for φ_c/ψ/ι/right ascension).
On `poc_b`'s trained checkpoint, the only one traced, gradients reach the periodic-head weights end to end through the combination construction: dL/d(combo_A) = 0.4245, dropping through the `double_angle` stage (dL/d(z_2φ_c,norm)=0.375) to dL/d(z_φ_c,raw)=0.570 and dL/d(z_ψ,raw)=0.514 — comparable in order of magnitude to the inclination head's 0.728, a size reference only since that head is itself partly collapsed (§6.7).
A single optimizer step, applied only to the two periodic heads and the combination log-variances, changed the weights and predictions of both heads, so the gradient path is live.
The chirp-mass, merger-time and SNR positive controls recover well (Fig. 2): chirp mass R²=0.921–0.961, merger time R²=0.901–0.921, SNR R²=0.749–0.794.
Sky position is a weaker control: its mean great-circle separation is 77.5°–87.1° against ≈90° for chance, with only `cnn_attention` clearly better (§6.8).

> **Figure 2.** Positive-control recovery (chirp mass) for the four down-selected models. `poc_a` and `tcn` are two runs of one configuration.
> File: `fig_controls.pdf`.

These checks show that the labels are clean, that gradients reach the periodic heads, and that the scalar heads learn.
They do not test the physics of the targets, and they did not reveal that the two combinations were assigned the wrong way round (§3.2).

> **Figure 3.** True label distributions. The declination, inclination and polarization panels show only part of each stored range, so about half the samples are not plotted; the resultants quoted in the text use all samples.
> File: `true_label_distributions.pdf`.

> **Figure 4.** Uncertainty weights exp(−s) of each head during the first campaign.
> File: `logvar_trajectories.pdf`.

## 6. Results of the First Campaign

The results in this section come from the runs trained before the assignment error was found.
The individual-angle errors are at chance by construction (§3.1); we report them as a consistency check and to describe how the networks fail.

### 6.1 Headline result

At epoch 79 (last-10-epoch mean), `poc_b`'s combination-space circular loss reads combo_A=0.9999, combo_B=0.9895 — both essentially at the ceiling value of 1 expected under random guessing.
Table 3 reports angular recovery for all four down-selected models at λ=0.01.

**Table 3.** Periodic-head recovery, four down-selected models, λ=0.01. `poc_a` and `tcn` are two runs of one configuration.

| Head | Model | circ_r | MAE_ang | Grade |
|---|---|---|---|---|
| φ_c | `poc_a` | 0.532 | 1.574 | XX |
| φ_c | `poc_b` | 0.971 | 1.572 | **COLLAPSE** |
| φ_c | `tcn` | 0.836 | 1.585 | XX |
| φ_c | `cnn_attention` | 0.385 | 1.594 | XX |
| ψ | `poc_a` | 0.966 | 0.785 | **COLLAPSE** |
| ψ | `poc_b` | 1.000 | 0.784 | **COLLAPSE** |
| ψ | `tcn` | 0.629 | 0.788 | ~ |
| ψ | `cnn_attention` | 0.395 | 0.778 | ~ |

`poc_b` (both heads) and `poc_a` (ψ only) are, by a systematic COLLAPSE grade (circ_r>0.9 *and* MAE_ang>0.5), genuinely mode-collapsed: `poc_b`'s ψ predictions place 99.9% of 5,000 validation samples in one 10°-wide histogram bin.
`tcn` and `cnn_attention` are not COLLAPSE-graded on either head — noisy and uninformative rather than collapsed — but MAE_ang sits at the null for both.
`poc_a` and `tcn` are one configuration yet differ on ψ (COLLAPSE vs. ~), so that grade distinguishes runs, not architectures.
Figure 5 shows predictions against truth.
None of the panels follows the diagonal, but the networks fail in different ways: `poc_b` gives almost one value of ψ for every event, `tcn` stays inside a band, and `cnn_attention` spreads its predictions widely.
Their mean errors are nearly the same, so the error alone does not tell these cases apart.

> **Figure 5.** First campaign: prediction against truth for all 5,000 validation events. Top: ψ, folded to its period π. Bottom: the combination that the strain constrains, built from the predicted angles. The dashed line marks perfect recovery.
> File: `fig_first_campaign.pdf`.

A direct forward-pass check makes the collapse concrete: three combo_A predictions from very different true angles (−1.45,−2.22,+1.76 rad) come back at 1.468,1.496,1.499 rad regardless of input.

### 6.2 Confound elimination

A direct code trace shows that in both training modes each loss acts on its intended heads; the error lay in which combination received the full weight (§3.2).
The gradient path is confirmed live end to end on `poc_b` (§5.1).
The collapse is confirmed genuine, not a metric artifact, by direct histogram inspection (§6.1).
The pre-registered interpretability gate (§7), which covers `poc_b` and `poc_a`, never clears at any λ tried, so these confound checks are reported directly against the trained checkpoints rather than inferred from a passing gate — an evidentiary substitution argued explicitly in §9.2.

### 6.3 Statistical significance

**Table 4.** Label-permutation bootstrap (N=10,000, one-sided). z>0: better than shuffled-null.

| Model | φ_c: z,p | ψ: z,p | ι: z,p |
|---|---|---|---|
| `poc_a` | −0.38, .649 | −0.82, .793 | +2.00, .0223 |
| `poc_b` | −0.39, .649 | −0.63, .740 | +2.58, .0052 |
| `tcn` | −1.18, .879 | −0.50, .692 | +2.58, .0059 |
| `cnn_attention` | −1.97, .976 | +1.33, .091 | +3.58, .0003 |

φ_c and ψ: 0 of 8 tests significant, as the symmetries require.
The combinations are the informative test, and we added it after the fact by building them from each run's predicted angles.
On the combination that the strain constrains, the four runs score between 1.552 and 1.585 rad.
The smallest p-value, 0.0138 for `tcn`, does not pass a four-test correction (0.05/4=0.0125) and is not repeated by `poc_a`, the other run of the same configuration (p=0.905).
ι reads significant in all four models at the uncorrected α=0.05 level, but applying a 12-test Bonferroni correction (0.05/12≈0.00417) leaves only `cnn_attention`'s p=0.0003 surviving; `poc_a` (p=0.0223), `poc_b` (p=0.0052), and `tcn` (p=0.0059) do not.
Inclination therefore reads as distinguishable from the shuffled null in one model under correction, and only without correction in the other three, in every case with an effect well below this study's materiality floor of 0.10 rad.
§6.7 shows that a very weak dependence on cos ι lies behind it.

### 6.4 SNR stratification

**Table 5.** Improvement over guessing in the high-SNR tercile (rad); positive is better than guessing.

| Head | `poc_a` | `poc_b` | `tcn` | `cnn_attention` |
|---|---|---|---|---|
| φ_c | −0.0293 | −0.0328 | +0.0209 | −0.0293 |
| ψ | −0.0004 | +0.0039 | +0.0078 | +0.0109 |

No head/model combination clears the 0.10 rad floor in the high-SNR tercile for φ_c or ψ (Table 5).
Three of the eight combinations improve monotonically with SNR (`tcn`/φ_c, `poc_b`/ψ, `cnn_attention`/ψ), with a high-SNR margin over chance of at most 0.021 rad.
The only such trend in φ_c, in `tcn`, does not reproduce in `poc_a`, the other run of the same configuration, whose high-SNR tercile is its worst.

### 6.5 Loss trajectory and failure signature

Across all 80 epochs, `poc_b`'s combination-space circular loss is flat within noise (Fig. 6); `poc_b` is the only one of the four models trained on, and logging, the combinations.
The gate's criterion fails in `poc_a`, `poc_b` and, post hoc, `tcn` (§7), but a low STD_ratio is not by itself evidence of a shrinking raw output: for a collapsed head it reads the collapse angle.
For `poc_b`'s ψ head the raw norms are 0.75–0.83, and a constant output at its collapse angle gives STD_ratio ≈ 0.25, the value on which it fails the gate.
`cnn_attention` does not share it: its STD_ratio stays inside the gate band for all 80 epochs (§7.3), yet its φ_c/ψ error sits at chance all the same.

> **Figure 6.** Circular loss during training and validation for all seven runs of the screen: the two combination losses for `poc_b`, the individual φ_c and ψ losses for the other six. The legend writes the combinations as φ_c±2ψ; the plotted quantities are 2φ_c±2ψ.
> File: `combo_loss_trajectories.pdf`.

### 6.6 The perturbation-trace probe: parked, not closed

The calibration stage of the multi-step perturbation trace failed on its pre-declared terms for every one of the four models: the mchirp positive control never reads directional even under favorable fresh-init conditions, so the probe's verdicts on the heads under test cannot be trusted.
In three of the four models the chirp-mass error on held-out samples did fall significantly during the probe, so the fault lies in how the probe scores direction, not in the training step.
One exception within that untrusted output: `cnn_attention` reads directional on both φ_c and ψ, but neither probe-loss change is significant (t=−0.56 and +0.94), so it carries no weight.
No salvage was attempted; the probe is stated as parked, not closed, and carried forward as future work (§9.7).

### 6.7 Inclination: partial mode collapse with a very weak signal

Inclination was used throughout as a same-model noise-floor calibration for judging φ_c/ψ's own band-to-band deviations, on the premise that its apparent failure was clean noise.
The bootstrap contradicts that premise (§6.3): ι is not uninformative in the sense of pure random guessing.
Its predictions cluster into a handful of preferred angles largely independent of the true value — partial mode collapse, quantified by this head's own circular resultant (circ_r=0.32–0.60 across the four models), well short of the circ_r>0.9 full-collapse grade used elsewhere for φ_c/ψ, but far above the ≈0 that either clean noise or genuine recovery would give.
A weak signal remains inside this collapse.
The strain determines cos ι but not ι itself, since ι and 2π−ι give the same waveform, so we also scored the predictions on cos ι.
The correlation between predicted and true cos ι is only 0.040–0.060, but the error on cos ι beats the shuffled null in all four runs (p≤0.0042).
The error on |cos ι| does not in any run (p≥0.25), which suggests that the signal is in the sign of cos ι.
Tellingly, the ranking tracks each run's own φ_c/ψ collapse severity: `poc_a` (ψ COLLAPSE-graded) and `poc_b` (COLLAPSE-graded on both heads) show the highest inclination circ_r, `tcn`/`cnn_attention` (not COLLAPSE-graded on either head) the lowest.
Because `poc_a` and `tcn` are one configuration, this is a property of the run and its training dynamics, not of the architecture — consistent with a shared training-dynamics origin across a run's periodic heads.
No φ_c/ψ deviation, face-on to edge-on, clears the 0.10 rad floor in either direction for any model (Table 6 gives the edge-on band); a companion check on a non-angular control (chirp mass, banded identically) shows small band-to-band spread (R² spread at most 0.017), ruling out the banding scheme itself as an alternative explanation.

**Table 6.** Improvement over guessing in the edge-on band (rad); positive is better than guessing.

| Head | `poc_a` | `poc_b` | `tcn` | `cnn_attention` |
|---|---|---|---|---|
| φ_c | +0.0028 | +0.0123 | −0.0457 | +0.0039 |
| ψ | −0.0019 | +0.0043 | −0.0240 | −0.0063 |

The largest deviation in that band, −0.0457 rad for φ_c in `tcn`, is worse than chance and does not appear in `poc_a`, the other run of the same configuration (+0.0028 rad).

### 6.8 `cnn_attention`'s partial sky-localization skill

Sky position was carried throughout as a control head, though a weak one (mean separation 77.5°–87.1° against ≈90° for chance); here it is tested for significance directly.

**Table 7.** Sky-position angular separation.

| Model | Bootstrap Δ (deg), z | High-SNR Δ | Verdict |
|---|---|---|---|
| `poc_a` | 3.43, +6.54σ | +3.01 | sub-floor |
| `poc_b` | 3.03, +5.51σ | +2.90 | sub-floor |
| `tcn` | 2.86, +5.21σ | +2.53 | sub-floor |
| `cnn_attention` | **12.58**, +23.23σ | **+15.53** | **Recovery** |

Three models show a statistically significant but sub-floor effect, the pattern inclination showed in the bootstrap (§6.3); for inclination §6.7 traces it to partial mode collapse, and sky position was not examined for that.
`cnn_attention` clears the materiality floor outright, and — since this model is known to memorize its training set on φ_c and ψ (§9.3) — the SNR discriminator resolves in favor of genuine recovery, not memorization: a hypothetical population-mean predictor scores only ≈89.4° (essentially at the null), and the actual error shrinks monotonically with SNR (80.15°→77.95°→74.47°).
The leading mechanism hypothesis is cross-detector H1/L1 amplitude-ratio information via the sky-dependent antenna pattern — an envelope cue, not carrier phase — so this finding is peripheral to, and does not affect, the φ_c/ψ null.

## 7. The Pre-Registered λ Retune

### 7.1 Why pre-register

We fixed the reading of the λ retune in advance, so that its interpretation could not depend on its result.
The criterion was written down — a Step 0 STD_ratio gate, a Bonferroni-corrected bootstrap on the combination angles, a 0.10 rad effect-size floor, and an SNR-monotonicity check — before any λ=0.05/0.10 result existed.
Because the combination construction depends on both source vectors jointly, the gate requires all four readings (both heads, on `poc_b` and on its control `poc_a`) to pass; a single failing reading keeps the whole round uninterpretable.
The pre-registration covers these two models only; `tcn` and `cnn_attention` are outside it.
It targets the combination angles, which only `poc_b` constructs, and includes `poc_a` as the matched control on the same trunk and λ.

### 7.2 Outcome across three λ values

**Table 8.** Step 0 gate, all three λ rounds, all four readings. The unhealthy fraction and the trend are taken over the last 40 epochs.

| λ | Reading | Unhealthy fraction | Trend per epoch | final STD_ratio | Gate |
|---|---|---|---|---|---|
| 0.01 | `poc_b` / φ_c | 0.225 | +0.00638 | 0.583 | FAIL |
| 0.01 | `poc_b` / ψ | 0.850 | −0.00402 | 0.251 | FAIL |
| 0.01 | `poc_a` / φ_c | 0.750 | −0.00721 | 0.407 | FAIL |
| 0.01 | `poc_a` / ψ | 1.000 | +0.00076 | 0.374 | FAIL |
| 0.05 | `poc_b` / φ_c | 1.000 | +0.00093 | 0.315 | FAIL |
| 0.05 | `poc_b` / ψ | 0.725 | +0.00679 | 0.531 | FAIL |
| 0.05 | `poc_a` / φ_c | 0.350 | −0.00561 | 0.522 | FAIL |
| 0.05 | `poc_a` / ψ | 0.425 | +0.00383 | 0.572 | FAIL |
| 0.10 | `poc_b` / φ_c | 0.000 | +0.00011 | 0.930 | PASS* |
| 0.10 | `poc_b` / ψ | 0.950 | +0.00326 | 0.421 | FAIL |
| 0.10 | `poc_a` / φ_c | 0.425 | −0.00453 | 0.546 | FAIL |
| 0.10 | `poc_a` / ψ | 0.650 | +0.00220 | 0.559 | FAIL |

*The one nominal PASS does not survive inspection.
`poc_b`'s φ_c at λ=0.10 clears every numeric gate threshold, but it predicts the same angle, 299.6°, for every validation event, with a spread of 0.16° (Fig. 7).
Its scatter plots show this from epoch 5 through epoch 80.
STD_ratio pools both vector components, so a head collapsed at one encoded angle θ_0 with unit norm reads |sin(θ_0−π/4)|, which depends on where it collapsed and can sit anywhere in [0,1].
With the collapse angle and the mean raw norm of 0.964 of this head, a constant output reads 0.929, and the measured value is 0.930.
STD_ratio therefore certifies neither angular diversity nor, for a collapsed head, norm health: nothing about clearing the numeric threshold guarantees the scatter plot will look healthy.

> **Figure 7.** The run that passes the numeric gate at λ=0.10 (`poc_b`): prediction against truth for a healthy head (left) and for the φ_c head that passes (right). The dashed line marks perfect recovery.
> File: `fig_collapse.pdf`.

With every reading at λ=0.10 either failing outright or failing on inspection, the round closes: λ alone is insufficient to stabilize this pipeline's ‖v‖-space for these heads.
Steps beyond the gate never ran, because no round cleared it: eleven of the twelve readings fail the numeric thresholds, and a round needs all four of its readings to pass.
Per the pre-registered decision table, this is filed as **uninterpretable**, not as a null result and not as counter-evidence, on its own narrow terms — a negative result about the retune mechanism, not the basis for this chapter's headline conclusion (§6); §9.2 reconciles the two.

### 7.3 The same criterion outside the pre-registration

After the fact, we applied the same numeric criterion to all four down-selected models at λ=0.01.
The chirp-mass head, the positive control of this check, passes in every run.
`tcn` fails on both heads (unhealthy fraction 0.700 for φ_c and 0.175 for ψ), as `poc_a` and `poc_b` do.
`cnn_attention` passes on both: none of its 80 epochs leaves the healthy band, and both late-window trends are within the limit (final STD_ratio 0.683 for φ_c and 0.758 for ψ).
It is not graded as collapsed (Table 3), and its scatter plots at epochs 40 and 80 show broadly spread predictions, not the flat line of the λ=0.10 case.
Its angular errors nevertheless show no significant improvement over the shuffled null (Table 4).
We report this pass but do not treat it as certification.
The criterion was never registered for this model, the later registered steps are defined on the combination angles, which this model does not construct, and the λ=0.10 case shows that a numeric pass alone is not proof of health.

## 8. Corrected Retrain with a Phase Control

### 8.1 Design

The first campaign cannot answer the question on its own.
Its combination model was trained with the wrong assignment, and it had no control that tests whether a network can read phase at all.
The retrain fixes both.
Each run is the network of §4 with the same seven heads; only the two periodic targets change:

- **H1 phase**: the phase of the signal in H1 at merger, with the L1 phase as second output. This is the positive control, because it is the most direct phase in the strain and needs no knowledge of sky position or polarization.
- **Merger**: 2φ_c±2ψ with the phase taken at merger, predicted by two direct heads.
- **20 Hz**: 2φ_c±2ψ at the dataset's 20 Hz reference, predicted by two direct heads.
- **20 Hz, built**: the same target, built from a φ_c head and a ψ head as in `poc_b`, with the assignment corrected.

In the last three, the combination that the strain constrains has weight 1 and the other has weight sin²ι.

The protocol was pre-registered before any run: both trunks, three seeds each, and the training settings of §4.5 with a learning-rate floor of 10⁻⁶.
A run *recovers* its target if it beats the shuffled null at p<0.05/6, improves on guessing by at least 0.10 rad, does not get worse from the low to the high SNR tercile, and also improves by at least 0.10 rad in the high tercile alone.
A target counts as recovered on a trunk only if all three seeds recover it.
If the H1-phase control is not recovered on a trunk, a null there is recorded as uninformative.
Six further runs, trained and validated on noise-free strain, are descriptive only.

**Table 9.** Corrected retrain: MAE_ang in radians on 5,000 validation events, one value per seed; guessing gives 1.571. Bold: recovered. †: significant, but not recovered. Noise-free runs are not graded. The bold `tcn` run separates only two halves of the circle (§8.3). “Built” marks the head construction of `poc_b`. The last column is the best achievable error (§3.3).

| Training data | Trunk | Target | MAE_ang per seed | Achievable |
|---|---|---|---|---|
| Fixed noise | `cnn_attention` | H1 phase | 1.517† / 1.550 / **1.430** | 0.603 |
| Fixed noise | `cnn_attention` | Merger | 1.554 / 1.593 / 1.583 | 0.800 |
| Fixed noise | `cnn_attention` | 20 Hz | 1.584 / 1.580 / 1.578 | 0.890 |
| Fixed noise | `cnn_attention` | 20 Hz, built | 1.576 / 1.567 / 1.561 | 0.890 |
| Fixed noise | `tcn` | H1 phase | 1.557 / 1.569 / 1.566 | 0.603 |
| Fixed noise | `tcn` | Merger | 1.571 / 1.575 / 1.582 | 0.800 |
| Fixed noise | `tcn` | 20 Hz | 1.565 / 1.569 / 1.560 | 0.890 |
| Fixed noise | `tcn` | 20 Hz, built | 1.560 / 1.560 / 1.558 | 0.890 |
|  |  |  |  |  |
| Noise-free | `cnn_attention` | H1 phase | 0.157 | – |
| Noise-free | `cnn_attention` | Merger | 1.566 | – |
| Noise-free | `cnn_attention` | 20 Hz | 1.582 | – |
| Noise-free | `tcn` | H1 phase | 0.096 | – |
| Noise-free | `tcn` | Merger | 1.099 | – |
| Noise-free | `tcn` | 20 Hz | 1.570 | – |
|  |  |  |  |  |
| Fresh noise | `cnn_attention` | H1 phase | **0.972** / **1.000** / **0.984** | 0.603 |
| Fresh noise | `cnn_attention` | Merger | 1.575 / 1.523† / 1.587 | 0.800 |
| Fresh noise | `cnn_attention` | 20 Hz | 1.577 / 1.582 / 1.578 | 0.890 |
| Fresh noise | `tcn` | H1 phase | 1.575 / **1.385** / 1.584 | 0.603 |
| Fresh noise | `tcn` | Merger | 1.590 / 1.569 / 1.584 | 0.800 |
| Fresh noise | `tcn` | 20 Hz | 1.560 / 1.560 / 1.561 | 0.890 |

### 8.2 Pre-registered outcome

No combination run beats the shuffled null on either trunk (Table 9, fixed noise; 18 runs, smallest p=0.129).
Correcting the assignment did not rescue the design of `poc_b`.

The control was not recovered either.
On `tcn` all three seeds collapse to a nearly constant output (circ_r=1.00).
On `cnn_attention` one seed of three recovers the H1 phase and a second shows a significant effect below the 0.10 rad floor.
By the registered rule, these nulls therefore do not say whether the networks can recover the combination.

The noise-free runs show that both networks can represent phase: they read the H1 phase to 0.157 rad (`cnn_attention`) and 0.096 rad (`tcn`).
The combination is harder even without noise.
At merger, `tcn` learns it in part (1.099 rad) and `cnn_attention` does not; at the 20 Hz reference, neither does.
These are single runs.

The training curves show two different failures with noise (Fig. 8, left, for `cnn_attention`).
`cnn_attention` memorizes: its training loss on the periodic targets ends between 0.17 and 0.62, while the validation loss stays between 0.81 and 1.02.
`tcn` does not fit even its training set, where the loss stays near 1 throughout.

### 8.3 Fresh noise in every epoch

A network that memorizes 25,000 fixed noisy examples may fail for lack of training data and not for lack of information.
We tested this by giving every training signal new noise in every epoch: the noise of another training event, with a random time shift and sign, drawn separately for each detector.
Training was extended to 200 epochs, and the learning-rate patience to 15 epochs.
The validation events were not changed.
This step was chosen after the registered outcome was known, so it is exploratory; its rules, including scoring at the final epoch, were fixed before its first run.

On `cnn_attention`, the H1 phase is now recovered in all three seeds, at 0.972, 1.000 and 0.984 rad.
This is 57–59% of the achievable improvement over guessing, and the error falls with SNR in every seed.
Training and validation loss fall together, so the memorization is gone (Fig. 8, right).

> **Figure 8.** Circular loss of `cnn_attention` during training, three seeds per panel, for the H1-phase control (top) and the merger combination (bottom), with fixed noise (left) and fresh noise in every epoch (right). Each curve is the mean over the two periodic targets.
> File: `fig_curves.pdf`.

> **Figure 9.** `cnn_attention` trained with fresh noise, for the control and the two combination targets. Top: estimate against truth for all 5,000 validation events, first seed; the dashed line marks perfect recovery. Bottom: distribution of the error, three seeds pooled, against the posterior estimate of §3.3 on 1,000 events. A flat distribution means that the estimate carries no information.
> File: `fig_errors.pdf`.

The combination is still not recovered (Fig. 9).
At the 20 Hz reference all three seeds are at chance.
At merger two seeds are at chance and one shows a small effect (1.523 rad, p=0.0002), below the 0.10 rad floor.
That seed reaches its lowest validation loss at the last epoch, so longer training might take it further.

On this network the null on the combination is now informative: with the same trunk and the same training, the network learns the phase of the signal in each detector when that phase is the target, but it does not learn 2φ_c±2ψ when the combination is.
The control and the combination were learned in separate runs, so this does not show that the runs trained on the combination read the phase internally.
Because the noise, the number of epochs, and the patience were changed together, the improvement in the control cannot be credited to the noise alone.

`tcn` behaves differently.
Neither combination is recovered in any seed (smallest p=0.68), but the control is not recovered reliably either: two seeds stay at chance with a nearly constant output, and one passes the recovery rule at 1.385 rad.
Figure 10 shows that the passing seed does not follow the diagonal.
Its estimates form two groups, and 42.4% of the events fall in a single 5° bin.
Replacing every estimate by the mean direction of its group changes the error only from 1.385 to 1.406 rad, while the same replacement costs `cnn_attention` at least 0.21 rad.
This run therefore separates two halves of the circle weakly and does not measure the phase.
Its loss leaves the chance level only after about epoch 160 of 200, so longer training might improve it.
By the same rule as before, the `tcn` nulls do not say whether this network can recover the combination.

> **Figure 10.** H1-phase control of `tcn` trained with fresh noise: estimate against truth for the three seeds, with the mean angular error above each panel. The middle run passes the numeric recovery rule. The dashed line marks perfect recovery.
> File: `fig_tcn_control.pdf`.

## 9. Discussion

### 9.1 What the null result means

The combination is in the strain and the networks do not deliver it.
Three steps separate the two.

The first is reading phase through noise.
With a fixed noisy training set the networks mostly fail at this step, and with fresh noise `cnn_attention` passes it when trained on the phase directly, while `tcn` does not do so reliably.

The second is geometry.
The phase seen in a detector also depends on sky position, inclination, and ψ through the antenna patterns, so a network must work out this contribution to turn the detector phases into the combination.
The best achievable error reflects this: at merger it rises from 0.603 rad for the H1 phase to 0.800 rad for the combination.

The third is the 20 Hz reference.
Moving from the phase at merger to the phase at 20 Hz requires the phase accumulated in between, which depends strongly on the masses.
The achievable error rises only to 0.890 rad, so little information is lost, but the target becomes a rapidly varying function of the masses, which may be hard for a network to learn.

On `cnn_attention` the control shows that the first step can be learned under this training.
This makes the later steps the more likely obstacle, but we did not test whether the runs trained on the combination complete the first step, and the runs do not separate the other two cleanly.
Without noise, `tcn` learns the merger combination in part and the 20 Hz combination not at all, which points to the reference as an additional difficulty; this rests on one seed.

### 9.2 What the first campaign contributes

The pre-registered gate of the first campaign (§7) never cleared, so that campaign has no certified result.
We had replaced it with four ungated checks: histogram inspection, a gradient trace, a permutation bootstrap, and stratification by SNR and inclination.
These checks show that the predictions carry no usable signal and that the gradient path of `poc_b` is intact.
They did not reveal that the combination was assigned the wrong way round, or that the individual-angle test could not have come out differently.
Both were found later, by checking the physics against the waveform generator.
We therefore do not rest the conclusion of this chapter on the first campaign.

### 9.3 Sufficiency of the architecture pool

The five trunk families were chosen as five distinct inductive-bias hypotheses, but only two of them (`tcn` and `cnn_attention`) carry the analysis after the down-selection of §4.2.
Within that pool, `cnn_attention` had capacity to spare: in the first campaign its training-split circular loss fell to 0.54–0.56 by epoch 80 while validation stayed flat at ≈1.0 (train–val gap +0.44 to +0.47), against gaps of +0.003 to +0.05 for the other three models (Fig. 11).
The fresh-noise runs show that this capacity can be turned to a phase target that generalizes once the noise can no longer be memorized.
We did not test larger networks, longer training, or larger sets of signals.

> **Figure 11.** Training and validation circular loss of the four first-campaign models.
> File: `four_models_train_val_loss.pdf`.

### 9.4 Relation to full-posterior methods

This result does not reopen a settled question.
Neural posterior estimation — conditional variational autoencoders [@gabbard2022vitamin], direct neural posterior-density approximations [@chua2020learning; @green2020complete], and conditional normalizing flows trained by simulation-based inference [@papamakarios2021normalizing; @cranmer2020frontier; @dax2021dingo; @dax2023dingois] — does not attempt a single value for a parameter the likelihood only partially constrains; it learns an amortized approximation to the full posterior and reproduces multimodal, disconnected structure directly, exactly as a stochastic sampler does [@veitch2015lalinference; @ashton2019bilby].
For a genuinely degenerate target such as φ_c/ψ at low inclination, a posterior-estimating network faces no obstacle in principle.
What this chapter tests is narrower: whether a point-estimating regression head — still found in fast detection-and-characterization pipelines not designed as full posterior samplers [@george2018deep] — fails safely or silently on a target of this kind.
It fails silently: the other heads look healthy while the periodic ones carry nothing.
The checks around it can fail silently too: a pre-registered interpretability gate can itself fail silently, passing a checkpoint that scatter-plot inspection reveals to be collapsed.
The contribution is a documented account of both failure modes, and of the bound and control that expose them.

### 9.5 Threats to validity

- The fresh-noise runs are exploratory, and they changed three settings at once.
- The evidence that phase can be learned through noise rests on one network, `cnn_attention`, and on runs trained on the phase itself. We did not probe the runs trained on the combination for it. The `tcn` control fails in two of three seeds, and we stopped at 200 epochs although one seed was still improving.
- The validation split also drove the learning-rate schedule and, in the registered runs, the choice of checkpoint. There is no separate test split.
- On `cnn_attention`, the registered checkpoint rule (lowest total validation loss) picked epochs 15–21, before the H1 phase was fully learned. At the final epoch the fixed-noise control is better (1.340–1.532 rad) but still far from the achievable error, and the combinations remain at chance.
- The best achievable error assumes the exact waveform family, priors, and noise spectrum of the dataset. It bounds methods on this simulated population, not on detector data.
- The noise-free runs use one seed per configuration.
- The individual heads of `poc_b` cannot show whether it learned the combinations. It is supervised only on 2φ_c±2ψ, which does not change under the joint shifts (φ_c+π,ψ) and (φ_c+π/2,ψ+π/2), so nothing ties its individual heads to the true branch. The test on the combinations (§6.3) is the one that counts for this model.
- The inclination head is trained with a Huber loss on a raw vector and the φ_c and ψ heads with a circular loss on a normalized one, and it is itself partly collapsed. The comparison by inclination band (§6.7) is therefore descriptive.
- The population is uniform in ι and not in cos ι, so it over-represents face-on systems, where the individual angles are most degenerate.
- The first campaign used one seed, 80 epochs, and one noise realization per event.
- The down-selection from five trunk families to two used positive-control R² with no numeric threshold.
- The perturbation-trace probe is open, not closed (§9.7).
- The dataset cannot be regenerated from a version-controlled script (§9.7), and its inclinations are drawn uniformly in ι, not isotropically (§4.1).

In the first campaign, `poc_a` and `tcn` are two runs of one configuration, and they differ on ψ (circ_r 0.966 vs. 0.629) and on φ_c (0.532 vs. 0.836), in opposite directions.
Run-to-run variation is therefore comparable to some differences between configurations, which is why the retrain uses three seeds.

### 9.6 Methodological lessons

Three lessons carry over to other studies of this kind.

**A null needs a bound.**
Chance-level error means nothing until one knows what error is possible.
Here the individual angles were impossible and the combination was not, and only a direct calculation told them apart.

**A null needs a control of the same type as the target.**
Chirp mass, merger time, and SNR were recovered throughout, and they said nothing about whether the networks could read phase.

**A passing gate is not proof that its subject matter is what the gate measures.**
The λ=0.10 false positive (§7) demonstrated this directly: a checkpoint that cleared every numeric gate threshold gave one constant answer for every event (Fig. 7), with a mean error of 1.572 rad that looks like ordinary guessing.
The recovery rule of the retrain has the same weakness: it passed a `tcn` run whose estimates carry little more than two answers (Fig. 10).
STD_ratio is a pooled-element statistic: it tracks the raw norm only for angularly spread predictions, and for a head collapsed at angle θ_0 it reads |sin(θ_0−π/4)| instead (§2.2); the corrective, as with the other lessons, is mechanism inspection — a scatter plot, not a summary statistic.

### 9.7 Future work

The most direct next step is a confirmatory, pre-registered version of the fresh-noise runs, with longer training and more signals.
A second is to give the network the geometry it lacks, by conditioning on sky position, inclination, or masses; the achievable error falls to 0.538 rad with known masses and to 0.165 rad with known masses and sky position.
A third is to predict the phase at merger in each detector, which `cnn_attention` learned, and to compute the combination from it analytically, given estimates of the masses, sky position, and inclination.

Several items from the first campaign remain open: dataset regeneration from a version-controlled generator, confirming the mechanism of `cnn_attention`'s sky-position skill, repairing the perturbation-trace probe, and recording a full software manifest for that campaign.

## 10. Conclusion

We set out to determine whether the coalescence phase and polarization angle of compact-binary signals can be recovered from strain by direct neural regression, individually or through their combination.

The individual angles cannot be recovered by any method, because exact symmetries of the strain leave them ambiguous.
The combination 2φ_c±2ψ is present in the strain, with a best achievable error of 0.890 rad against 1.571 rad for guessing.
The regression networks tested here do not recover it.
With the noise drawn afresh in every epoch, `cnn_attention` learns to read the phase of the signal in a detector when trained on it directly, and still does not recover the combination when trained on that.
An inability to learn phase from noisy strain therefore does not explain the failure on that network, although we did not test whether the runs trained on the combination read the phase internally.
`tcn` does not read the phase reliably, so its failure on the combination is not evidence either way.

This is a limit of these networks, their training set, and their training budget, and not a limit of the data.
The first campaign of this study would have supported the stronger and wrong statement that the combination cannot be recovered.
A direct bound on the achievable error and a control on phase itself are what prevented it.

## Appendix: Claim-to-artifact map

This appendix follows the traceability convention of the accompanying code repository: every quantitative claim above is backed by a versioned artifact, listed here with its repository-relative path.
All paths are relative to this study's directory in that repository.

| Claim / table / figure | Artifact |
|---|---|
| Table 2, architecture screen (§4.2) | `runs/*/history.csv`, final epoch, via `scripts/make_tables.py` |
| Analytic sweep (§3, Fig. 1) | `combo_sweep_output/combo_sweep_20261224_211742.{md,csv,pdf}` |
| Figs. 2, 5, 7, 8, 9, 10 | `paper_figures.py`; sources listed in `paper_figures_output/` |
| Constant output behind the gate pass (§7) | `collapse_output/collapse_20261225_195128.md` |
| Best achievable error (§3.3) | `ceiling_output/ceiling_20261224_214506.md` |
| Combination construction (§4.3) | `formulae_reference.md` § A.1.5/A.2 |
| Gradient-chain numbers (§5.1) | `diagnostic_output/diagnostic_checks_20260916_113913.log` |
| Table 3 | `analysis_output/analysis_report_20261019_125442.md` |
| Table 4, Bonferroni correction | `bootstrap_output/bootstrap_ang_mae_20260916_113955.md` |
| SNR stratification (§6.4) | `snr_output/snr_stratification_20260916_113730.md` |
| Table 5 | `snr_output/snr_stratification_20260916_113730.md`, via `scripts/make_tables.py` |
| Table 6, band spread of the control | `inclination_output/inclination_stratification_20260916_113601.md`, `inclination_output/inclination_control_stratification_20260916_113639.md` |
| Inclination analysis (§6.7) | `inclination_output/inclination_stratification_20260923_132228.md`; partial-collapse scatter, `inclination_output/inclination_scatter_20260923_132228.{png,pdf}` |
| Table 7, sky-position finding (§6.8) | `bootstrap_output/bootstrap_sky_separation_20260918_151359.md`, `snr_output/snr_stratification_sky_position_20260918_153412.md` |
| Table 8, STD_ratio false-positive | `diagnostic_output/diagnostic_logvar_gate_20260916_085902.md`; scatter PNGs |
| Post hoc gate readings (§7.3) | `diagnostic_output/diagnostic_gate_all_models_20261130_104835.md`; `cnn_attention` scatter PNGs |
| Memorization-gap numbers (§9.3) | `diagnostic_output/four_models_train_val_loss.{png,pdf}` |
| Combination test on the first campaign (§6.3) | `combo_bootstrap_output/combo_bootstrap_20261224_165242.md` |
| Correlation with cos ι (§6.7) | `inclination_output/inclination_cos_20261224_165336.md` |
| Table 9, registered runs (§8.2) | `preregistration_retrain.md`, `retrain_output/retrain_eval_20261225_032314.{md,csv}` |
| Table 9, fresh noise (§8.3) | `exploratory_fresh_noise.md`, `retrain_output/retrain_eval_fresh_final_20261225_223130.{md,csv}` |
| Two-answer check (§8.3) | `two_answer_output/two_answer_20261226_010643.md` |
| Training curves and shares of the achievable margin | `retrain_output/retrain_eval_trajectories_20261225_032735.md`, `retrain_eval_fresh_trajectories_20261225_223606.md` |
| Final-epoch scores of the registered runs | `retrain_output/retrain_eval_final_20261225_032752.md` |
| Learning-rate floors and uncertainty weights (§4.5) | `audit_items_output/audit_items_20261225_182908.md` |
| Figs. 3, 4, 6 | `diagnostic_checks.py`; `diagnostic_output/` |
| Sweep behind the inverted assignment (§3.2) | `sweep_1_1_ratio_vs_iota.csv`, `prereq_checks_output/prereq_checks_20260914_160834.log` |
| Fitted curriculum weight (§3.4) | `curriculum_dip_output/curriculum_dip_20261101_115902.md` |
| Reference phase in the generator (§4.1) | `ml-gw-search/mlgwsc-1/gen.py`, `ml-gw-search/extended_mass/gen.py` |
| Combination assignment and exact strain invariances | `pycbc_combo_check_output/pycbc_combo_check_20261223_150143.md` |

One number in this chapter is derived rather than printed in its source artifact: the Bonferroni threshold 0.00417 in §6.3 is 0.05/12, arithmetic on the twelve bootstrap tests, not a value stated in `bootstrap_ang_mae_20260916_113955.md` itself.

### Data and code availability

All training and evaluation code, configuration files, and analysis scripts are versioned in the accompanying code repository.
The dataset file (`combined_repackaged.hdf`) is not itself version-controlled or regenerable from a tracked generator script; this gap is stated as an open item in §9.7, not closed by this chapter.
