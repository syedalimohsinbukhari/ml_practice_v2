#!/usr/bin/env python
"""Predictions behind the false PASS of the lambda = 0.10 gate (POC_B, phi_c head).

The training-time scatter plot shows two flat bands at one angle modulo 2 pi.  This script reads the
final checkpoint, saves its predictions for the paper figure, and compares the measured STD ratio with
the value a constant output gives, |v| |sin(theta0 - pi/4)|.  Control: chirp mass R2 >= 0.9.

    CUDA_VISIBLE_DEVICES= python experiments/phic_psi_poc-redo/collapse_example.py   (CPU is enough)

Output: collapse_output/collapse_<ts>.{log,md}, collapse_predictions_<ts>.npz
"""

import numpy as np
import tensorflow as tf

from gwml.data.loader import load_arrays
from gwml.data.transforms import TargetTransforms
from gwml.training.train import latest_run_dir, load_config
from posthoc_common import HERE, circ_r, start
from train_poc import build_sumdiff_trainer

OUT = HERE / "collapse_output"


def main():
    ts, stamp = start(OUT, "collapse")
    cfg = load_config(str(HERE / "config_lam010_retune_b.yaml"))
    run = latest_run_dir(cfg).resolve()
    strain, params = load_arrays(cfg["data"]["path"], "validation", max_samples=5000)
    tr = TargetTransforms.from_json(run / "transforms.json")
    t = build_sumdiff_trainer(cfg)
    t(strain[:1])
    t.load_weights(str(run / "final.weights.h5"))
    raw = {k: np.concatenate([np.asarray(t(strain[i:i + 128], training=False)[k]) for i in range(0, len(strain), 128)])
           for k in ("coa_phase", "mchirp")}
    enc = tr.transform(params)["coa_phase"]
    v = raw["coa_phase"]
    phi = np.arctan2(v[:, 0], v[:, 1]) % (2 * np.pi)
    true = params[:, 3]
    pred_mc = np.ravel(tr.inverse({"mchirp": raw["mchirp"]})["mchirp"])
    r2 = 1 - np.sum((params[:, 0] - pred_mc) ** 2) / np.sum((params[:, 0] - params[:, 0].mean()) ** 2)
    r = circ_r(phi, 2 * np.pi)
    th0 = np.angle(np.mean(np.exp(1j * phi))) % (2 * np.pi)
    spread = np.degrees(np.sqrt(-2 * np.log(r)))
    norm = np.linalg.norm(v, axis=1).mean()
    ratio = v.std() / enc.std()
    pred_ratio = norm * abs(np.sin(th0 - np.pi / 4))
    err = np.abs((phi - true + np.pi) % (2 * np.pi) - np.pi).mean()
    np.savez_compressed(OUT / f"collapse_predictions_{ts}.npz", phic_true=true, phic_pred=phi, mchirp_true=params[:, 0], mchirp_pred=pred_mc)
    txt = f"""# The false PASS of the λ = 0.10 gate

**Generated**: {stamp}
**Script**: `collapse_example.py` (auto-generated report, do not hand-edit).
**Run**: `{run.relative_to(HERE.parents[1])}`, final weights, 5000 validation events.

Control, chirp mass R² = {r2:.3f}: **{'PASS' if r2 >= 0.9 else 'FAIL'}**.

| Quantity (φc head) | Value |
|---|---|
| Mean predicted angle | {np.degrees(th0):.1f}° ({th0:.3f} rad) |
| circ_r | {r:.5f} |
| Circular standard deviation | {spread:.2f}° |
| Mean raw norm | {norm:.3f} |
| STD ratio, measured | {ratio:.3f} |
| STD ratio of a constant output at this angle and norm | {pred_ratio:.3f} |
| Mean angular error | {err:.3f} rad (chance 1.571) |
"""
    print(txt)
    (OUT / f"collapse_{ts}.md").write_text(txt)


if __name__ == "__main__":
    main()
