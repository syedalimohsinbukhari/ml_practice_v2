#!/usr/bin/env python
"""Which of 2φc+2ψ / 2φc−2ψ does the real generator's strain depend on?

Settles two points raised by ``antigravity_audit/ANTIGRAVITY_AUDIT.md`` against the
dataset's actual generator rather than the toy model in ``curriculum.py``:

* C1 — Step 1.1 (``prereq_checks.py``) named ``combo_B`` (2φc−2ψ) the well-constrained
  combination for cos ι > 0, and ``config_poc.yaml`` trains on that.  The toy model's
  own face-on harness says the signal depends only on ``combo_A`` (2φc+2ψ) there.
  The toy's F+/F× handedness is not the LAL one, so only the real generator decides.
* C2 — for a dominant-(2,2)-mode waveform the strain should be exactly invariant under
  (φc+π, ψ) and (φc+π/2, ψ+π/2), which would make individual φc/ψ unlearnable.

The waveform and projection follow ``ml-gw-search/mlgwsc-1/gen.py`` (IMRPhenomD,
``get_td_waveform(coa_phase=..., inclination=...)``, f_lower = 20 Hz, Δt = 1/2048 s,
``Detector.project_wave(hp, hc, ra, dec, pol_angle)`` for H1 and L1).  Whitening, time
slicing and SNR rescaling are linear and common to every variant, so they are omitted.

Metric.  Sweep one combination over [0, 2π) with the other fixed (φc = (A+B)/4,
ψ = (A−B)/4) and record the two-detector strain s_v.  The spread
    sqrt(mean_v ||s_v − mean(s)||²) / sqrt(mean_v ||s_v||²)
is ≈ 0 if the strain ignores the swept combination and of order 1 if it depends on it.

Controls (must read correctly or the verdicts are untrusted):
* φc+π/2 alone and ψ+π/2 alone each negate the strain: relative change must be ≈ 2.
* The same sweep on ``curriculum.py``'s toy signal must reproduce combo_A for cos ι > 0.

CPU only; needs pycbc (run with ``ml-gw-search``'s venv, pycbc 2.9.0):
    ../ml-gw-search/.venv/bin/python experiments/phic_psi_poc-redo/pycbc_combo_check.py

Output:
    pycbc_combo_check_output/pycbc_combo_check_<timestamp>.{log,md}
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

OUT_DIR = HERE / "pycbc_combo_check_output"

DELTA_T = 1.0 / 2048.0
F_LOWER = 20.0
MASS1, MASS2 = 35.0, 25.0
INJECTION_TIME = 1_245_000_000.0
DETECTORS = ("H1", "L1")
N_SWEEP = 16
N_SKY = 6
SEED = 20261223
IOTAS = [0.05, 0.40, np.pi / 4, 1.20, 1.55, np.pi - 0.40, np.pi - 0.05, 2 * np.pi - 0.40]
CONFIG_ASSIGNMENT = "combo_B"  # config_poc.yaml: well_constrained_combo for cos ι ≥ 0


class _Tee:
    def __init__(self, path):
        self.stdout = sys.stdout
        self.file = open(path, "w", buffering=1)

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def make_strain_fn():
    import pycbc.detector
    import pycbc.waveform

    dets = [pycbc.detector.Detector(d) for d in DETECTORS]
    pad = 4096

    def strain(phic, psi, iota, ra, dec):
        hp, hc = pycbc.waveform.get_td_waveform(
            approximant="IMRPhenomD", mass1=MASS1, mass2=MASS2,
            coa_phase=phic, inclination=iota, delta_t=DELTA_T, f_lower=F_LOWER,
        )
        t0 = INJECTION_TIME + hp.get_sample_times()[0]
        hp.start_time = t0
        hc.start_time = t0
        for h in (hp, hc):
            h.append_zeros(pad)
            h.prepend_zeros(pad)
        return np.concatenate(
            [d.project_wave(hp, hc, ra, dec, psi).numpy() for d in dets]
        )

    return strain


def make_toy_fn():
    from curriculum import detector_signal, project_to_R_delta

    Phi = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)

    def strain(phic, psi, iota, a, b):
        R, d = project_to_R_delta(detector_signal(psi, phic, iota, a, b, Phi), Phi)
        return np.array([R * np.cos(d), R * np.sin(d)])

    return strain


def sweep_spread(fn, which, iota, sky, fixed):
    vals = np.linspace(0.0, 2.0 * np.pi, N_SWEEP, endpoint=False)
    s = []
    for v in vals:
        cA, cB = (v, fixed) if which == "A" else (fixed, v)
        s.append(fn((cA + cB) / 4.0, (cA - cB) / 4.0, iota, *sky))
    s = np.array(s)
    num = np.mean(np.sum((s - s.mean(axis=0)) ** 2, axis=1))
    den = np.mean(np.sum(s ** 2, axis=1))
    return float(np.sqrt(num / den))


def rel_change(fn, base, shifted, iota, sky):
    s0 = fn(*base, iota, *sky)
    s1 = fn(*shifted, iota, *sky)
    return float(np.linalg.norm(s1 - s0) / np.linalg.norm(s0))


def main():
    OUT_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %z")
    stamp = stamp[:-2] + ":" + stamp[-2:]
    sys.stdout = _Tee(OUT_DIR / f"pycbc_combo_check_{ts}.log")

    import pycbc

    rng = np.random.default_rng(SEED)
    pyc = make_strain_fn()
    toy = make_toy_fn()
    skies = [(rng.uniform(0, 2 * np.pi), np.arcsin(rng.uniform(-1, 1))) for _ in range(N_SKY)]
    toy_skies = [tuple(rng.normal(size=2)) for _ in range(N_SKY)]

    print(f"pycbc {pycbc.__version__}; IMRPhenomD m1={MASS1} m2={MASS2}, f_lower={F_LOWER} Hz, "
          f"{N_SKY} sky positions, {N_SWEEP}-point sweeps, seed {SEED}")

    rows = []
    for iota in IOTAS:
        out = {"iota": iota, "cos": float(np.cos(iota))}
        for name, fn, sks in (("pycbc", pyc, skies), ("toy", toy, toy_skies)):
            sA, sB = [], []
            for sky in sks:
                fixed = rng.uniform(0, 2 * np.pi)
                sA.append(sweep_spread(fn, "A", iota, sky, fixed))
                sB.append(sweep_spread(fn, "B", iota, sky, fixed))
            out[f"{name}_A"] = float(np.mean(sA))
            out[f"{name}_B"] = float(np.mean(sB))
        rows.append(out)
        print(f"ι={iota:.3f} cos={out['cos']:+.3f}  pycbc spread A={out['pycbc_A']:.4f} "
              f"B={out['pycbc_B']:.4f}   toy A={out['toy_A']:.4f} B={out['toy_B']:.4f}")

    # Symmetry and control shifts on the real generator.
    shifts = {
        "φc+π (C2, expect 0)": (np.pi, 0.0),
        "φc+π/2, ψ+π/2 (C2, expect 0)": (np.pi / 2, np.pi / 2),
        "φc+π/2 alone (control, expect 2)": (np.pi / 2, 0.0),
        "ψ+π/2 alone (control, expect 2)": (0.0, np.pi / 2),
    }
    sym = {k: [] for k in shifts}
    for iota in IOTAS:
        for sky in skies[:3]:
            phic0, psi0 = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
            for k, (dp, ds) in shifts.items():
                sym[k].append(rel_change(pyc, (phic0, psi0), (phic0 + dp, psi0 + ds), iota, sky))
    print("\nRelative strain change under shifts (max over ι × 3 sky positions):")
    for k, v in sym.items():
        print(f"  {k:<36s} min={min(v):.3e} max={max(v):.3e}")

    # Verdicts.
    controls_ok = all(abs(v - 2.0) < 1e-6 for k in shifts if "control" in k for v in sym[k])

    def winner(r, name):
        return "combo_A" if r[f"{name}_A"] > r[f"{name}_B"] else "combo_B"

    pos = [r for r in rows if r["cos"] > 0.5]
    neg = [r for r in rows if r["cos"] < -0.5]
    toy_ok = all(winner(r, "toy") == "combo_A" for r in pos) and all(
        winner(r, "toy") == "combo_B" for r in neg)
    pyc_pos = sorted({winner(r, "pycbc") for r in pos})
    pyc_neg = sorted({winner(r, "pycbc") for r in neg})
    sym_max = {k: max(v) for k, v in sym.items()}

    print(f"\nControls (shift alone negates strain): {'PASS' if controls_ok else 'FAIL'}")
    print(f"Toy reproduction (combo_A for cos ι > 0.5): {'PASS' if toy_ok else 'FAIL'}")
    print(f"Real generator, cos ι > 0.5: well-constrained = {pyc_pos}")
    print(f"Real generator, cos ι < -0.5: well-constrained = {pyc_neg}")
    print(f"config_poc.yaml assignment for cos ι ≥ 0: {CONFIG_ASSIGNMENT}")

    md = OUT_DIR / f"pycbc_combo_check_{ts}.md"
    with open(md, "w") as f:
        f.write("# Which combination does the real generator's strain depend on?\n\n")
        f.write(f"**Generated**: {stamp}\n")
        f.write("**Script**: `pycbc_combo_check.py` (auto-generated report, do not hand-edit).\n")
        f.write(f"**Setup**: pycbc {pycbc.__version__}, IMRPhenomD, m1 = {MASS1}, m2 = {MASS2}, "
                f"f_lower = {F_LOWER} Hz, H1+L1 via `Detector.project_wave`, {N_SKY} sky positions, "
                f"{N_SWEEP}-point sweeps, seed {SEED}.\n\n")
        f.write("Spread ≈ 0: the strain ignores the swept combination; spread ≈ 1: it depends on it.\n\n")
        f.write("## Controls\n\n")
        f.write(f"- φc+π/2 alone and ψ+π/2 alone negate the strain (relative change 2): "
                f"**{'PASS' if controls_ok else 'FAIL'}**.\n")
        f.write(f"- Toy model (`curriculum.py`) reproduces combo_A for cos ι > 0.5 and combo_B for "
                f"cos ι < −0.5: **{'PASS' if toy_ok else 'FAIL'}**.\n\n")
        f.write("## Sweep spread per inclination\n\n")
        f.write("| ι (rad) | cos ι | pycbc: sweep combo_A | pycbc: sweep combo_B | toy: combo_A | toy: combo_B |\n")
        f.write("|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['iota']:.3f} | {r['cos']:+.3f} | {r['pycbc_A']:.4f} | {r['pycbc_B']:.4f} | "
                    f"{r['toy_A']:.4f} | {r['toy_B']:.4f} |\n")
        f.write("\n## Symmetry shifts on the real generator\n\n")
        f.write("Relative strain change ||s' − s|| / ||s||, over all ι above × 3 sky positions.\n\n")
        f.write("| Shift | min | max |\n|---|---|---|\n")
        for k, v in sym.items():
            f.write(f"| {k} | {min(v):.3e} | {max(v):.3e} |\n")
        f.write("\n## Verdicts\n\n")
        f.write(f"- Real generator, cos ι > 0.5: well-constrained combination = **{', '.join(pyc_pos)}**.\n")
        f.write(f"- Real generator, cos ι < −0.5: well-constrained combination = **{', '.join(pyc_neg)}**.\n")
        f.write(f"- `config_poc.yaml` trains with `well_constrained_combo: {CONFIG_ASSIGNMENT}` for cos ι ≥ 0 "
                f"(sign-dependent): **{'MATCHES' if pyc_pos == [CONFIG_ASSIGNMENT] else 'INVERTED'}** "
                f"relative to the real generator.\n")
        f.write(f"- Exact (φc+π) invariance: max relative change {sym_max['φc+π (C2, expect 0)']:.3e}.\n")
        f.write(f"- Exact (φc+π/2, ψ+π/2) invariance: max relative change "
                f"{sym_max['φc+π/2, ψ+π/2 (C2, expect 0)']:.3e}.\n")
        if not (controls_ok and toy_ok):
            f.write("\n**A control failed: the verdicts above are untrusted.**\n")
    print(f"\nReport: {md}")


if __name__ == "__main__":
    main()
