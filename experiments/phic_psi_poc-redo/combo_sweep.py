#!/usr/bin/env python
"""Corrected Step 1.1: which combination does the strain depend on, as a function of ι?

Replaces the verdict of ``prereq_checks.py`` Step 1.1, which named ``combo_B`` (2φc−2ψ)
the well-constrained combination for cos ι > 0.  That sweep scored each combination by
|Pearson r| between the swept value and (R, δ).  A correlation ignores how large the change
is, and δ is a wrapped angle, so a 1e-7 rad ripple could outscore a full 2π rotation
(``antigravity_audit/ANTIGRAVITY_AUDIT.md`` C1).  ``prereq_checks.py`` and its outputs are
kept as the record of what was run.

Measure used here (same as ``pycbc_combo_check.py``): sweep one combination over a full
turn with the other fixed and record the strain s_v;
    spread = sqrt(mean_v ||s_v − mean(s)||² / mean_v ||s_v||²).
0 means the strain ignores that combination; 1 means all of its power follows it.

Closed form.  With A = 2φc+2ψ and B = 2φc−2ψ the dominant-mode strain is a sum of one term
rotating with A, amplitude ∝ k1+k2 = (1+cos ι)²/2, and one rotating with B, amplitude
∝ k1−k2 = (1−cos ι)²/2, so for a single detector
    spread_A = (1+c)² / sqrt((1+c)⁴+(1−c)⁴),   spread_B = (1−c)² / sqrt((1+c)⁴+(1−c)⁴).
The two are equal only at edge-on (c = 0), at 1/sqrt(2).

Three independent routes are compared: closed form, the toy model of ``curriculum.py``
(200 sky draws), and the dataset's real generator (PyCBC IMRPhenomD, H1+L1).

Controls: toy vs closed form < 1e-10; PyCBC vs closed form < 0.02; spread_A² + spread_B² = 1.

The last section reruns the old correlation score at one near-face-on ι, with and without
the duplicated orbital-phase endpoint, to test the audit's explanation of the inversion.

CPU only; needs pycbc:
    ../ml-gw-search/.venv/bin/python experiments/phic_psi_poc-redo/combo_sweep.py

Output:
    combo_sweep_output/combo_sweep_<timestamp>.{log,md,csv,png,pdf}
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime

import numpy as np

from curriculum import _random_sky_coefficients, detector_signal, project_to_R_delta
from pycbc_combo_check import HERE, _Tee, make_strain_fn, sweep_spread

OUT_DIR = HERE / "combo_sweep_output"
N_SKY_TOY, N_SKY_PYCBC, SEED = 200, 6, 42
IOTA_TOY = np.linspace(0.02, np.pi - 0.02, 101)
IOTA_PYCBC = np.linspace(0.05, np.pi - 0.05, 13)
TOY_TOL, PYCBC_TOL = 1e-10, 0.02
IOTA_DIAG = 0.05


def closed_form(iota):
    c = np.cos(iota)
    a, b = (1 + c) ** 2, (1 - c) ** 2
    n = np.sqrt(a ** 2 + b ** 2)
    return a / n, b / n


def toy_strain(phic, psi, iota, a, b, _Phi=np.linspace(0, 2 * np.pi, 64, endpoint=False)):
    R, d = project_to_R_delta(detector_signal(psi, phic, iota, a, b, _Phi), _Phi)
    return np.array([R * np.cos(d), R * np.sin(d)])


def old_score(iota, sky, endpoint, rng, n=50):
    """The superseded |corr| score of prereq_checks.py, plus the size of the δ change."""
    Phi = np.linspace(0, 2 * np.pi, 100, endpoint=endpoint)
    score, dsize = {"A": [], "B": []}, {"A": [], "B": []}
    for a, b in sky:
        for which in "AB":
            fixed, vals = rng.uniform(0, 6 * np.pi), np.linspace(0, 6 * np.pi, n)
            R, d = [], []
            for v in vals:
                cA, cB = (v, fixed) if which == "A" else (fixed, v)
                r_, d_ = project_to_R_delta(
                    detector_signal((cA - cB) / 4, (cA + cB) / 4, iota, a, b, Phi), Phi)
                R.append(r_)
                d.append(d_)
            score[which].append(abs(np.corrcoef(vals, R)[0, 1]) + abs(np.corrcoef(vals, d)[0, 1]))
            z = np.exp(1j * np.array(d))
            dsize[which].append(np.std(np.angle(z * np.conj(z[0]))))
    return {k: float(np.mean(v)) for k, v in score.items()}, {k: float(np.median(v)) for k, v in dsize.items()}


def main():
    OUT_DIR.mkdir(exist_ok=True)
    now = datetime.now().astimezone()
    ts, stamp = now.strftime("%Y%m%d_%H%M%S"), now.isoformat(timespec="minutes").replace("T", " ", 1)
    stamp = stamp[:16] + " " + stamp[16:]
    sys.stdout = _Tee(OUT_DIR / f"combo_sweep_{ts}.log")
    rng = np.random.default_rng(SEED)
    print(f"Corrected Step 1.1 sweep — {stamp}")

    sky = _random_sky_coefficients(N_SKY_TOY, rng)
    rows = []
    for iota in IOTA_TOY:
        sA = [sweep_spread(toy_strain, "A", iota, s, rng.uniform(0, 2 * np.pi)) for s in sky]
        sB = [sweep_spread(toy_strain, "B", iota, s, rng.uniform(0, 2 * np.pi)) for s in sky]
        rows.append(("toy", iota, np.mean(sA), np.mean(sB)))
    pyc = make_strain_fn()
    skies = [(rng.uniform(0, 2 * np.pi), np.arcsin(rng.uniform(-1, 1))) for _ in range(N_SKY_PYCBC)]
    for iota in IOTA_PYCBC:
        sA = [sweep_spread(pyc, "A", iota, s, rng.uniform(0, 2 * np.pi)) for s in skies]
        sB = [sweep_spread(pyc, "B", iota, s, rng.uniform(0, 2 * np.pi)) for s in skies]
        rows.append(("pycbc", iota, np.mean(sA), np.mean(sB)))
        cA, cB = closed_form(iota)
        print(f"ι={iota:.3f} cos={np.cos(iota):+.3f}  pycbc A={rows[-1][2]:.4f} B={rows[-1][3]:.4f}  "
              f"closed form A={cA:.4f} B={cB:.4f}")

    err, unit = {}, {}
    for src in ("toy", "pycbc"):
        r = [x for x in rows if x[0] == src]
        err[src] = max(max(abs(x[2] - closed_form(x[1])[0]), abs(x[3] - closed_form(x[1])[1])) for x in r)
        unit[src] = max(abs(x[2] ** 2 + x[3] ** 2 - 1) for x in r)
    ok = {"toy": err["toy"] < TOY_TOL, "pycbc": err["pycbc"] < PYCBC_TOL}
    right = all((x[2] > x[3]) == (np.cos(x[1]) > 0) for x in rows if abs(np.cos(x[1])) > 1e-6)
    print(f"\nmax |toy − closed form| = {err['toy']:.2e} ({'PASS' if ok['toy'] else 'FAIL'})")
    print(f"max |pycbc − closed form| = {err['pycbc']:.2e} ({'PASS' if ok['pycbc'] else 'FAIL'})")
    print(f"combo_A wins at every cos ι > 0 and combo_B at every cos ι < 0: {right}")

    diag = {}
    for endpoint in (True, False):
        diag[endpoint] = old_score(IOTA_DIAG, sky, endpoint, np.random.default_rng(SEED))
        s, d = diag[endpoint]
        print(f"old score at ι={IOTA_DIAG}, duplicated endpoint={endpoint}: A={s['A']:.4f} B={s['B']:.4f} "
              f"(B/A={s['B'] / s['A']:.3f}); size of δ change A={d['A']:.2e} B={d['B']:.2e} rad")

    with open(OUT_DIR / f"combo_sweep_{ts}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "iota_rad", "cos_iota", "spread_A", "spread_B", "closed_A", "closed_B"])
        for src, i, a, b in rows:
            w.writerow([src, i, np.cos(i), a, b, *closed_form(i)])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.8))
    g = np.linspace(0, np.pi, 400)
    A, B = closed_form(g)
    ax.plot(g, A, "C0-", label=r"$2\varphi_c+2\psi$")
    ax.plot(g, B, "C1--", label=r"$2\varphi_c-2\psi$")
    p = [x for x in rows if x[0] == "pycbc"]
    ax.plot([x[1] for x in p], [x[2] for x in p], "C0o", ms=5)
    ax.plot([x[1] for x in p], [x[3] for x in p], "C1s", ms=5)
    ax.axvline(np.pi / 2, color="0.6", lw=0.8)
    ax.set_xlabel(r"inclination $\iota$ [rad]")
    ax.set_ylabel("strain dependence (spread)")
    ax.set_xlim(0, np.pi)
    ax.legend(frameon=False, loc="center left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"combo_sweep_{ts}.png", dpi=200)
    fig.savefig(OUT_DIR / f"combo_sweep_{ts}.pdf")
    plt.close(fig)

    with open(OUT_DIR / f"combo_sweep_{ts}.md", "w") as f:
        f.write("# Corrected Step 1.1: strain dependence on 2φc ± 2ψ against inclination\n\n")
        f.write(f"**Generated**: {stamp}\n**Script**: `combo_sweep.py` (auto-generated report, do not hand-edit).\n")
        f.write(f"**Setup**: closed form; toy model, {N_SKY_TOY} sky draws, {len(IOTA_TOY)} inclinations; "
                f"PyCBC IMRPhenomD H1+L1, {N_SKY_PYCBC} sky positions, {len(IOTA_PYCBC)} inclinations; seed {SEED}.\n\n")
        f.write("Spread 0: the strain ignores the combination; spread 1: all its power follows it.\n\n")
        f.write("## Controls\n\n")
        f.write(f"- Toy against closed form: max difference {err['toy']:.2e}: **{'PASS' if ok['toy'] else 'FAIL'}**.\n")
        f.write(f"- PyCBC against closed form: max difference {err['pycbc']:.2e}: **{'PASS' if ok['pycbc'] else 'FAIL'}**.\n")
        f.write(f"- spread_A² + spread_B² = 1: max deviation {unit['toy']:.2e} (toy), {unit['pycbc']:.2e} (PyCBC).\n\n")
        f.write("## Verdict\n\n")
        f.write(f"- 2φc+2ψ (combo_A) dominates at every tested cos ι > 0 and 2φc−2ψ (combo_B) at every cos ι < 0: **{right}**.\n")
        f.write("- The amplitude ratio of the two terms is ((1+cos ι)/(1−cos ι))², infinite face-on and 1 edge-on.\n\n")
        f.write("## PyCBC sweep\n\n| ι (rad) | cos ι | spread A | spread B | closed A | closed B |\n|---|---|---|---|---|---|\n")
        for _, i, a, b in p:
            f.write(f"| {i:.3f} | {np.cos(i):+.3f} | {a:.4f} | {b:.4f} | {closed_form(i)[0]:.4f} | {closed_form(i)[1]:.4f} |\n")
        f.write(f"\n## Why the old score inverted the assignment (ι = {IOTA_DIAG}, 200 sky draws)\n\n")
        f.write("| Orbital-phase grid | old score A | old score B | B/A | median δ change A (rad) | median δ change B (rad) |\n|---|---|---|---|---|---|\n")
        for e, name in ((True, "duplicated endpoint (as run)"), (False, "endpoint removed")):
            s, d = diag[e]
            f.write(f"| {name} | {s['A']:.4f} | {s['B']:.4f} | {s['B'] / s['A']:.3f} | {d['A']:.2e} | {d['B']:.2e} |\n")
    print(f"\nReport: {OUT_DIR / f'combo_sweep_{ts}.md'}")


if __name__ == "__main__":
    main()
