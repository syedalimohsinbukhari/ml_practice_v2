#!/usr/bin/env python
"""Does the inclination head recover cos ι, the part of ι the strain identifies?

Why: the chapter (§6.7) reads the inclination head as partial mode collapse with
predictions "largely independent of the true value", judged from a raw-ι scatter.  The
waveform is exactly invariant under ι ↔ 2π − ι (``UNDERSTANDING.md`` §4.1), so sin ι is
unidentifiable while cos ι is identifiable; a head that learned cos ι and guessed the sign
of sin ι would show a weak raw-ι scatter but a real cos ι relation.  The permutation
bootstrap's significant inclination results (``bootstrap_ang_mae_20260916_113955.md``)
point the same way (``antigravity_audit/ANTIGRAVITY_AUDIT.md`` M2).  Post hoc, descriptive.

Per run (validation split, 5,000 samples):
* cos ι̂ vs cos ι: Pearson r, R² (1 − SSE/SST, ι̂ used directly as the predictor), MAE with a
  10,000-shuffle one-sided permutation test;
* |cos ι̂| vs |cos ι| (face-on vs edge-on, sign-free): Pearson r and permutation test;
* sin ι̂ vs sin ι: Pearson r (expected ≈ 0, unidentifiable — a built-in negative control);
* circ_r of ι̂, for comparison with ``inclination_stratification_20260923_132228.md``.

Positive control: ``mchirp`` R² in the same run must be ≥ 0.9 (reported 0.92–0.96).

Usage (GPU machine; loads best.weights.h5 and calls trainer.predict):
    python experiments/phic_psi_poc-redo/inclination_cos_eval.py

Output:
    inclination_output/inclination_cos_<timestamp>.{log,md}
    inclination_output/inclination_cos_scatter_<timestamp>.{png,pdf}
    inclination_output/inclination_cos_predictions_<timestamp>.npz
"""

from __future__ import annotations

import numpy as np

from posthoc_common import (
    CONFIGS, HERE, N_BOOTSTRAP, N_SAMPLES, circ_r, permutation_test, predict_run, start,
)

OUT_DIR = HERE / "inclination_output"


def r2(true, pred):
    return float(1 - np.sum((true - pred) ** 2) / np.sum((true - true.mean()) ** 2))


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def _mae(t, p):
    return float(np.mean(np.abs(p - t)))


def main():
    ts, stamp = start(OUT_DIR, "inclination_cos")
    print(f"Inclination cos ι evaluation — {stamp}\n")

    results, arrays = {}, {}
    for label, cfg in CONFIGS.items():
        print("─" * 90 + f"\n{label}")
        try:
            out = predict_run(cfg)
        except Exception as e:
            print(f"  ✗ {e}")
            continue
        pred, true = out["pred"], out["true"]
        it, ip = np.ravel(true["inclination"]), np.ravel(pred["inclination"])
        ct, cp = np.cos(it), np.cos(ip)
        st, sp = np.sin(it), np.sin(ip)
        mt, mp = np.ravel(true["mchirp"]), np.ravel(pred["mchirp"])

        r = {
            "run_dir": out["run_dir"],
            "mchirp_r2": r2(mt, mp),
            "cos_r": pearson(ct, cp),
            "cos_r2": r2(ct, cp),
            "cos_test": permutation_test(ct, cp, _mae),
            "abscos_r": pearson(np.abs(ct), np.abs(cp)),
            "abscos_test": permutation_test(np.abs(ct), np.abs(cp), _mae),
            "sin_r": pearson(st, sp),
            "circ_r": circ_r(ip),
        }
        r["control_ok"] = r["mchirp_r2"] >= 0.9
        results[label] = r
        arrays.update({f"{label}|iota_true": it, f"{label}|iota_pred": ip})
        print(f"  run: {out['run_dir']}")
        print(f"  mchirp R² = {r['mchirp_r2']:.3f} ({'PASS' if r['control_ok'] else 'FAIL'})")
        print(f"  cos:  r = {r['cos_r']:+.3f}, R² = {r['cos_r2']:+.3f}, "
              f"MAE z = {r['cos_test']['z']:+.2f}, p = {r['cos_test']['p']:.4f}")
        print(f"  |cos|: r = {r['abscos_r']:+.3f}, MAE z = {r['abscos_test']['z']:+.2f}, "
              f"p = {r['abscos_test']['p']:.4f}")
        print(f"  sin:  r = {r['sin_r']:+.3f} (expected ≈ 0)   circ_r(ι̂) = {r['circ_r']:.3f}")

    np.savez_compressed(OUT_DIR / f"inclination_cos_predictions_{ts}.npz", **arrays)

    # Figure: cos ι̂ vs cos ι, one panel per run.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(results)
    fig, axes = plt.subplots(1, max(len(labels), 1), figsize=(4 * max(len(labels), 1), 4),
                             squeeze=False)
    for ax, label in zip(axes[0], labels):
        it, ip = arrays[f"{label}|iota_true"], arrays[f"{label}|iota_pred"]
        ax.scatter(np.cos(it), np.cos(ip), s=2, alpha=0.3)
        ax.plot([-1, 1], [-1, 1], "k--", lw=0.8)
        ax.set_title(f"{label}  r = {results[label]['cos_r']:+.2f}")
        ax.set_xlabel(r"true $\cos\iota$")
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
    axes[0][0].set_ylabel(r"predicted $\cos\hat\iota$")
    fig.tight_layout()
    png = OUT_DIR / f"inclination_cos_scatter_{ts}.png"
    fig.savefig(png, dpi=150)
    fig.savefig(png.with_suffix(".pdf"))
    plt.close(fig)

    md = OUT_DIR / f"inclination_cos_{ts}.md"
    with open(md, "w") as f:
        f.write("# Inclination head: recovery of cos ι\n\n")
        f.write(f"**Generated**: {stamp}\n")
        f.write("**Script**: `inclination_cos_eval.py` (auto-generated report, do not hand-edit).\n")
        f.write(f"**Samples**: {N_SAMPLES} validation; **shuffles**: {N_BOOTSTRAP}; one-sided; "
                "p = (k+1)/(B+1). Post hoc, descriptive.\n\n")
        f.write("cos ι is identifiable from the strain; sin ι is not (ι ↔ 2π − ι invariance), "
                "so the sin row is a negative control expected near 0.\n\n")
        f.write("| Run | mchirp R² (control ≥ 0.9) | cos r | cos R² | cos MAE z | cos p | "
                "\\|cos\\| r | \\|cos\\| z | \\|cos\\| p | sin r | circ_r(ι̂) |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
        for label, r in results.items():
            f.write(f"| {label} | {r['mchirp_r2']:.3f} {'PASS' if r['control_ok'] else 'FAIL'} | "
                    f"{r['cos_r']:+.3f} | {r['cos_r2']:+.3f} | {r['cos_test']['z']:+.2f} | "
                    f"{r['cos_test']['p']:.4f} | {r['abscos_r']:+.3f} | {r['abscos_test']['z']:+.2f} | "
                    f"{r['abscos_test']['p']:.4f} | {r['sin_r']:+.3f} | {r['circ_r']:.3f} |\n")
        f.write(f"\nFigure: `{png.name}` / `{png.with_suffix('.pdf').name}`. "
                f"Predictions: `inclination_cos_predictions_{ts}.npz`.\n")
        bad = [l for l, r in results.items() if not r["control_ok"]]
        if bad:
            f.write(f"\n**Positive control failed for {', '.join(bad)}: those rows are untrusted.**\n")
    print(f"\nReport: {md}")


if __name__ == "__main__":
    main()
