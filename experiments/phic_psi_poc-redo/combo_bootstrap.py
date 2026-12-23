#!/usr/bin/env python
"""Permutation bootstrap on the combination angles 2φc ± 2ψ, all four analysed runs.

Why: ``bootstrap_ang_mae.py`` tests the individual φc/ψ angles, which cannot be learned
at all (the strain is exactly invariant under (φc+π, ψ) and (φc+π/2, ψ+π/2);
``pycbc_combo_check_output/``), and which for ``poc_b`` cannot reveal learning of the
combinations either.  ``preregistration_lam_retune.md`` Step 1 prescribed this test on
the combination angles for ``poc_b``, gated behind Step 0, which never passed; this is
that test run post hoc, so it certifies nothing and is reported as descriptive.

What is tested, per run (validation split, 5,000 samples, 10,000 shuffles, one-sided):
* the **observable** combination per sample: 2φc+2ψ where cos ι ≥ 0, 2φc−2ψ where
  cos ι < 0 (which one the strain depends on was established on the real generator,
  ``pycbc_combo_check.py``), pooled and in |cos ι| bands;
* combo_A and combo_B separately, pooled;
* the **unobservable** combination per sample, as a negative control that should read null
  wherever |cos ι| is large.

Combination angles are built from the decoded heads exactly as ``trainer.py`` builds them
in direction: angle(combo_A) = 2φ̂c + 2ψ̂, angle(combo_B) = 2φ̂c − 2ψ̂ (mod 2π), where the ψ
head's decoded angle has period π, so 2ψ̂ spans [0, 2π).

Controls (verdicts untrusted unless both pass):
* positive control: ``mchirp`` MAE must beat its shuffled null decisively (z > 10);
* reproduction: individual φc/ψ ang_MAE must match ``bootstrap_ang_mae_20260916_113955.md``
  to 5e-4, confirming the same checkpoints and decoding.

p-values use (k+1)/(B+1).  Note that ``poc_b`` was trained with the combination assignment
inverted (``config_poc.yaml``: combo_B weighted 1 for cos ι ≥ 0, combo_A by sin²ι), so a
null here is a null for that training setup, not for poc mode in general.

Usage (GPU machine; loads best.weights.h5 and calls trainer.predict):
    python experiments/phic_psi_poc-redo/combo_bootstrap.py

Output:
    combo_bootstrap_output/combo_bootstrap_<timestamp>.{log,md}
    combo_bootstrap_output/combo_predictions_<timestamp>.npz
"""

from __future__ import annotations

import numpy as np

from posthoc_common import (
    CONFIGS, HERE, N_BOOTSTRAP, N_SAMPLES, ang_mae, circ_r, permutation_test,
    predict_run, repro_check, start,
)

OUT_DIR = HERE / "combo_bootstrap_output"
TWO_PI = 2 * np.pi
BANDS = {
    "face-on (abs cos ι > 0.9)": lambda c: np.abs(c) > 0.9,
    "intermediate (abs cos ι 0.5–0.9)": lambda c: (np.abs(c) > 0.5) & (np.abs(c) <= 0.9),
    "edge-on (abs cos ι ≤ 0.5)": lambda c: np.abs(c) <= 0.5,
}


def _ang(t, p):
    return ang_mae(t, p, TWO_PI)


def _mae(t, p):
    return float(np.mean(np.abs(p - t)))


def combos(phic, psi):
    a = (2 * phic + 2 * psi) % TWO_PI
    b = (2 * phic - 2 * psi) % TWO_PI
    return a, b


def main():
    ts, stamp = start(OUT_DIR, "combo_bootstrap")
    print(f"Combination-angle permutation bootstrap — {stamp}")
    print(f"N bootstrap = {N_BOOTSTRAP}, validation samples = {N_SAMPLES}\n")

    results, arrays = {}, {}
    for label, cfg in CONFIGS.items():
        print("─" * 90 + f"\n{label}")
        try:
            out = predict_run(cfg)
        except Exception as e:  # keep going for the other runs
            print(f"  ✗ {e}")
            continue
        pred, true = out["pred"], out["true"]
        repro_ok, repro_msg = repro_check(label, pred, true)
        print(f"  run: {out['run_dir']}\n  reproduction: {repro_msg}")

        cos_i = np.cos(np.ravel(true["inclination"]))
        pa, pb = combos(np.ravel(pred["coa_phase"]), np.ravel(pred["polarization_angle"]))
        ta, tb = combos(np.ravel(true["coa_phase"]), np.ravel(true["polarization_angle"]))
        pos = cos_i >= 0
        p_obs, t_obs = np.where(pos, pa, pb), np.where(pos, ta, tb)
        p_uno, t_uno = np.where(pos, pb, pa), np.where(pos, tb, ta)

        r = {"run_dir": out["run_dir"], "repro_ok": repro_ok, "repro_msg": repro_msg}
        r["mchirp"] = permutation_test(np.ravel(true["mchirp"]), np.ravel(pred["mchirp"]), _mae)
        r["observable"] = permutation_test(t_obs, p_obs, _ang)
        r["unobservable"] = permutation_test(t_uno, p_uno, _ang)
        r["combo_A"] = permutation_test(ta, pa, _ang)
        r["combo_B"] = permutation_test(tb, pb, _ang)
        r["bands"] = {}
        for name, sel in BANDS.items():
            m = sel(cos_i)
            r["bands"][name] = {
                "observable": permutation_test(t_obs[m], p_obs[m], _ang),
                "unobservable": permutation_test(t_uno[m], p_uno[m], _ang),
            }
        r["circ_r_A"], r["circ_r_B"] = circ_r(pa), circ_r(pb)
        r["control_ok"] = r["mchirp"]["z"] > 10
        results[label] = r
        arrays.update({f"{label}|{k}": v for k, v in {
            "combo_A_pred": pa, "combo_A_true": ta, "combo_B_pred": pb, "combo_B_true": tb,
            "cos_iota_true": cos_i,
        }.items()})

        print(f"  mchirp control: z = {r['mchirp']['z']:+.1f} ({'PASS' if r['control_ok'] else 'FAIL'})")
        for k in ("observable", "unobservable", "combo_A", "combo_B"):
            x = r[k]
            print(f"  {k:<13s} obs={x['observed']:.4f} null={x['null_mean']:.4f} "
                  f"z={x['z']:+.2f} p={x['p']:.4f}")
        for name, b in r["bands"].items():
            x = b["observable"]
            print(f"    {name:<26s} n={x['n']:<5d} observable obs={x['observed']:.4f} "
                  f"null={x['null_mean']:.4f} z={x['z']:+.2f} p={x['p']:.4f}")
        print(f"  circ_r of predicted combo_A / combo_B: {r['circ_r_A']:.3f} / {r['circ_r_B']:.3f}")

    np.savez_compressed(OUT_DIR / f"combo_predictions_{ts}.npz", **arrays)

    md = OUT_DIR / f"combo_bootstrap_{ts}.md"
    with open(md, "w") as f:
        f.write("# Permutation bootstrap on the combination angles 2φc ± 2ψ\n\n")
        f.write(f"**Generated**: {stamp}\n")
        f.write("**Script**: `combo_bootstrap.py` (auto-generated report, do not hand-edit).\n")
        f.write(f"**Samples**: {N_SAMPLES} validation; **shuffles**: {N_BOOTSTRAP}; one-sided; "
                "p = (k+1)/(B+1); chance ang_MAE = π/2 ≈ 1.5708.\n")
        f.write("**Status**: post hoc. `preregistration_lam_retune.md` Step 1 prescribed this test for "
                "`poc_b` behind a Step 0 gate that never passed, so nothing here is certified.\n\n")
        f.write("Observable combination: 2φc+2ψ where cos ι ≥ 0, 2φc−2ψ where cos ι < 0 "
                "(`pycbc_combo_check_output/`). `poc_b` was trained with that assignment inverted.\n\n")

        f.write("## Controls\n\n| Run | mchirp z (must be > 10) | Reproduction of individual ang_MAE |\n|---|---|---|\n")
        for label, r in results.items():
            f.write(f"| {label} | {r['mchirp']['z']:+.1f} {'PASS' if r['control_ok'] else 'FAIL'} | "
                    f"{'PASS' if r['repro_ok'] else 'FAIL'}: {r['repro_msg']} |\n")

        f.write("\n## Pooled\n\n| Run | Combination | Observed | Null mean | z | p |\n|---|---|---|---|---|---|\n")
        for label, r in results.items():
            for k in ("observable", "unobservable", "combo_A", "combo_B"):
                x = r[k]
                f.write(f"| {label} | {k} | {x['observed']:.4f} | {x['null_mean']:.4f} | "
                        f"{x['z']:+.2f} | {x['p']:.4f} |\n")

        f.write("\n## Observable combination by |cos ι| band\n\n"
                "| Run | Band | n | Observed | Null mean | z | p | unobservable z |\n"
                "|---|---|---|---|---|---|---|---|\n")
        for label, r in results.items():
            for name, b in r["bands"].items():
                x, u = b["observable"], b["unobservable"]
                f.write(f"| {label} | {name} | {x['n']} | {x['observed']:.4f} | {x['null_mean']:.4f} | "
                        f"{x['z']:+.2f} | {x['p']:.4f} | {u['z']:+.2f} |\n")

        f.write("\n## Collapse of the predicted combinations\n\n| Run | circ_r combo_A | circ_r combo_B |\n|---|---|---|\n")
        for label, r in results.items():
            f.write(f"| {label} | {r['circ_r_A']:.3f} | {r['circ_r_B']:.3f} |\n")

        f.write("\n## Verdict per run\n\n")
        for label, r in results.items():
            trusted = r["control_ok"] and r["repro_ok"]
            x = r["observable"]
            sig = x["p"] < 0.05 and x["z"] > 0
            f.write(f"- `{label}`: observable combination "
                    f"{'beats' if sig else 'does not beat'} its shuffled null "
                    f"(z = {x['z']:+.2f}, p = {x['p']:.4f})"
                    f"{'' if trusted else ' — **a control failed; untrusted**'}.\n")
        f.write("\nPredictions (combination angles, true cos ι) are saved in "
                f"`combo_predictions_{ts}.npz` for further CPU-side analysis.\n")
    print(f"\nReport: {md}")


if __name__ == "__main__":
    main()
