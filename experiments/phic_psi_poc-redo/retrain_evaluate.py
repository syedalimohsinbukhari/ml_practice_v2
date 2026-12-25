#!/usr/bin/env python
"""Score every completed retrain run by the rules of ``preregistration_retrain.md``.

    python experiments/phic_psi_poc-redo/retrain_evaluate.py [--root runs/phic_psi_retrain] [--selftest]

``--selftest`` checks the scoring on synthetic predictions (chance, recovered, collapsed) and exits.
Output: retrain_output/retrain_eval_<ts>.{log,md}, retrain_eval_<ts>.csv, retrain_predictions_<ts>.npz
"""

from __future__ import annotations

import argparse
import csv
import gc

import numpy as np
import yaml

from posthoc_common import HERE, ROOT, ang_mae, circ_r, permutation_test, start
from retrain_train import ARMS, HEADS, TRUNKS, build_trainer, load_split

OUT_DIR = HERE / "retrain_output"
TWO_PI = 2 * np.pi
CHANCE = np.pi / 2
FLOOR = 0.10            # rad
ALPHA = 0.05 / 6        # six noisy test cells: arms M, R, P × two trunks
Z_CONTROL_R2 = 0.9
NORM_RANGE = (0.3, 3.0)


def score_angles(true, pred, snr, cosi):
    f = lambda t, p: ang_mae(t, p, TWO_PI)
    s = permutation_test(true, pred, f)
    q = np.quantile(snr, [1 / 3, 2 / 3])
    terc = [f(true[m], pred[m]) for m in (snr < q[0], (snr >= q[0]) & (snr < q[1]), snr >= q[1])]
    s.update(mae=s["observed"], margin=CHANCE - s["observed"], terciles=terc, first1000=f(true[:1000], pred[:1000]),
             face=f(true[np.abs(cosi) > 0.9], pred[np.abs(cosi) > 0.9]),
             edge=f(true[np.abs(cosi) <= 0.5], pred[np.abs(cosi) <= 0.5]), circ_r=circ_r(pred))
    s["monotonic"] = terc[0] >= terc[1] >= terc[2]
    s["significant"] = s["p"] < ALPHA and s["margin"] > 0
    s["recovered"] = bool(s["significant"] and s["margin"] >= FLOOR and s["monotonic"] and CHANCE - terc[2] >= FLOOR)
    return s


def selftest():
    rng = np.random.default_rng(0)
    n = 5000
    t, snr, c = rng.uniform(0, TWO_PI, n), rng.uniform(7, 15, n), np.cos(rng.uniform(0, TWO_PI, n))
    chance = score_angles(t, rng.uniform(0, TWO_PI, n), snr, c)
    good = score_angles(t, (t + rng.normal(size=n) * 12 / snr) % TWO_PI, snr, c)
    dead = score_angles(t, (1.0 + 0.01 * rng.normal(size=n)) % TWO_PI, snr, c)
    assert not chance["significant"] and good["recovered"] and not dead["recovered"] and dead["circ_r"] > 0.99
    print("selftest PASS:", *(f"{k} margin {v['margin']:+.3f} p {v['p']:.4f}" for k, v in
                              (("chance", chance), ("recovered", good), ("collapsed", dead))))


def evaluate_run(run_dir, weights="best"):
    import tensorflow as tf
    from gwml.data.transforms import TargetTransforms
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    x, y, p, (a, b) = load_split(cfg, "validation")
    tr = TargetTransforms.from_json(run_dir / "transforms.json")
    t = build_trainer(cfg)
    t(x[:1])
    t.load_weights(str(run_dir / f"{weights}.weights.h5"))
    pred = tr.inverse(t.predict(x, batch_size=256, verbose=0))
    del t
    tf.keras.backend.clear_session()
    gc.collect()
    cosi, snr = np.cos(p[:, 2]), p[:, 9]
    u, v = np.ravel(pred["coa_phase"]), np.ravel(pred["polarization_angle"])
    pa, pb = ((2 * u + 2 * v) % TWO_PI, (2 * u - 2 * v) % TWO_PI) if cfg["arm"] == "P" else (u % TWO_PI, 2 * v % TWO_PI)
    if cfg["arm"] == "H":
        est, tru = pa, a                       # H1 is the control; L1 is reported alongside
        other = score_angles(b, pb, snr, cosi)
    else:
        pos = cosi >= 0
        est, tru = np.where(pos, pa, pb), np.where(pos, a, b)
        other = score_angles(np.where(pos, b, a), np.where(pos, pb, pa), snr, cosi)
    s = score_angles(tru, est, snr, cosi)
    mc = np.ravel(pred["mchirp"])
    s["mchirp_r2"] = float(1 - np.sum((p[:, 0] - mc) ** 2) / np.sum((p[:, 0] - p[:, 0].mean()) ** 2))
    s["other_margin"], s["other_z"] = other["margin"], other["z"]
    h = np.genfromtxt(run_dir / "history.csv", delimiter=",", names=True)
    last = h[-40:]
    norms = [np.median(last[f"val_norm_mean_{k}"]) for k in ("coa_phase", "polarization_angle")]
    s["norms"], s["healthy"] = norms, all(NORM_RANGE[0] <= n <= NORM_RANGE[1] for n in norms)
    k = ("combo_A", "combo_B") if cfg["arm"] == "P" else ("coa_phase", "polarization_angle")
    tl, vl = (np.mean([h[f"{pre}circular_loss_{j}"] for j in k], 0) for pre in ("", "val_"))
    s.update(train_loss_end=tl[-1], val_loss_min=vl.min(), val_loss_min_epoch=int(vl.argmin()) + 1, val_loss_end=vl[-1],
             best_epoch=int(np.argmin(h["val_loss"])) + 1, epochs=len(h), run_dir=str(run_dir), arm=cfg["arm"],
             trunk=cfg["model"]["trunk"], seed=cfg["train"]["seed"], clean=cfg["clean"])
    return s, est, tru


def cell_verdict(runs, control_ok):
    """Verdict for one arm × trunk cell of noisy runs."""
    if any(r["mchirp_r2"] < Z_CONTROL_R2 or not r["healthy"] for r in runs):
        return "UNINTERPRETABLE (control or norm gate failed)"
    if all(r["recovered"] for r in runs):
        return "RECOVERED"
    if any(r["recovered"] for r in runs):
        return "NOT REPRODUCIBLE (recovered in some seeds only)"
    if all(r["significant"] for r in runs):
        return "DETECTED, below the recovery criterion"
    if any(r["significant"] for r in runs):
        return "NOT REPRODUCIBLE (significant in some seeds only)"
    if runs[0]["arm"] != "H" and not control_ok:
        return "NULL, but the H1-phase control failed on this trunk: not informative about the combination"
    return "NULL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/phic_psi_retrain")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--weights", choices=("best", "final"), default="best",
                    help="best = registered rule; final = exploratory check, written under its own stem")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    fresh = "fresh" in a.root
    STEM = "retrain_eval" + ("_fresh" if fresh else "") + ("" if a.weights == "best" else "_final")
    ts, stamp = start(OUT_DIR, STEM)
    selftest()
    stem = STEM
    rows, arrays = [], {}
    for d in sorted((ROOT / a.root).glob("*/*")):
        if not (d / "final.weights.h5").exists():
            print("skipping incomplete run", d)
            continue
        s, est, tru = evaluate_run(d, a.weights)
        rows.append(s)
        arrays[f"{d.parent.name}|est"], arrays[f"{d.parent.name}|true"] = est, tru
        print(f"{d.parent.name:<28s} MAE {s['mae']:.4f} margin {s['margin']:+.4f} z {s['z']:+.2f} p {s['p']:.4f} "
              f"terciles {np.round(s['terciles'], 3)} circ_r {s['circ_r']:.2f} mchirp R² {s['mchirp_r2']:.3f} "
              f"train loss {s['train_loss_end']:.3f} val {s['val_loss_end']:.3f}{'  RECOVERED' if s['recovered'] else ''}")
    np.savez_compressed(OUT_DIR / f"{stem.replace('eval', 'predictions')}_{ts}.npz", **arrays)
    keys = ["arm", "trunk", "seed", "clean", "mae", "margin", "z", "p", "first1000", "face", "edge", "monotonic", "significant",
            "recovered", "circ_r", "mchirp_r2", "healthy", "other_margin", "other_z", "train_loss_end", "val_loss_min",
            "val_loss_min_epoch", "val_loss_end", "best_epoch", "epochs", "run_dir"]
    with open(OUT_DIR / f"{stem}_{ts}.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(keys + ["snr_low", "snr_mid", "snr_high", "norm_1", "norm_2"])
        w.writerows([r[k] for k in keys] + list(r["terciles"]) + list(r["norms"]) for r in rows)
    with open(OUT_DIR / f"{stem}_{ts}.md", "w") as f:
        f.write(f"# Retrain evaluation{'' if a.weights == 'best' else ': final-epoch weights'}{' — exploratory' if fresh or a.weights == 'final' else ''}\n\n**Runs**: `{a.root}`\n**Generated**: {stamp}\n**Script**: `retrain_evaluate.py` (auto-generated report, do not hand-edit).\n"
                f"**Rules**: `{'exploratory_fresh_noise.md' if fresh else 'preregistration_retrain.md'}`; chance {CHANCE:.4f} rad, floor {FLOOR} rad, α = {ALPHA:.5f}.\n\n")
        for clean in (False, True):
            f.write(f"## {'Noise-free' if clean else 'Noisy'} runs\n\n### Verdict per cell\n\n")
            for trunk in TRUNKS:
                cells = {m: [r for r in rows if (r["arm"], r["trunk"], r["clean"]) == (m, trunk, clean)] for m in ARMS}
                ok = bool(cells["H"]) and all(r["recovered"] for r in cells["H"])
                for m in ARMS:
                    if cells[m]:
                        f.write(f"- {m} × {trunk} ({len(cells[m])} seeds): **{cell_verdict(cells[m], ok)}**\n")
            f.write("\n### Runs\n\n| Arm | Trunk | Seed | MAE | margin | z | p | SNR terciles | face-on | edge-on | circ_r | mchirp R² | norms | train / val loss at end | best epoch |\n"
                    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
            for r in (r for r in rows if r["clean"] == clean):
                f.write(f"| {r['arm']} | {r['trunk']} | {r['seed']} | {r['mae']:.4f} | {r['margin']:+.4f} | {r['z']:+.2f} | {r['p']:.4f} | "
                        f"{' / '.join(f'{x:.3f}' for x in r['terciles'])} | {r['face']:.3f} | {r['edge']:.3f} | {r['circ_r']:.2f} | {r['mchirp_r2']:.3f} | "
                        f"{r['norms'][0]:.2f}, {r['norms'][1]:.2f} | {r['train_loss_end']:.3f} / {r['val_loss_end']:.3f} | {r['best_epoch']} |\n")
            f.write("\n")
    print("Report:", OUT_DIR / f"{stem}_{ts}.md")


if __name__ == "__main__":
    main()
