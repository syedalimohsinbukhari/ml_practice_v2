#!/usr/bin/env python
"""Full training trajectories, truth-vs-estimate scatter and share of the achievable margin for the retrain campaign.

    python experiments/phic_psi_poc-redo/retrain_trajectories.py [--fresh]

CPU only. Reads the newest retrain_eval_*.csv and retrain_predictions_*.npz (--fresh: final-epoch scores of the
exploratory fresh-noise arm) plus every run's history.csv.
Output: retrain_output/retrain_eval_trajectories_<ts>.{log,md}, retrain_curves_<ts>.{png,pdf}, retrain_scatter_<ts>.{png,pdf}
"""

import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from posthoc_common import HERE, ROOT, start

OUT = HERE / "retrain_output"
CHANCE = np.pi / 2
CEILING = {"H": 0.6026, "M": 0.7997, "R": 0.8901, "P": 0.8901}   # ceiling_20261224_214506.md, "nothing known"
ARMS, TRUNKS = ("H", "M", "R", "P"), ("cnn_attention", "tcn")
COL = {"101": "#0072B2", "202": "#D55E00", "303": "#009E73"}


def fmt(v):
    return " / ".join(f"{x:.2f}" for x in v)


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    fresh = "--fresh" in sys.argv[1:]
    tag = "_fresh" if fresh else ""
    ts, stamp = start(OUT, f"retrain_eval{tag}_trajectories")
    src = sorted(OUT.glob("retrain_eval_fresh_final_2*.csv" if fresh else "retrain_eval_2*.csv"))[-1]
    rows = list(csv.DictReader(open(src)))
    z = np.load(OUT / src.name.replace("retrain_eval_", "retrain_predictions_").replace(".csv", ".npz"))
    lines = []
    for r in rows:
        h = np.genfromtxt(ROOT / r["run_dir"] / "history.csv", delimiter=",", names=True)
        ks = ("combo_A", "combo_B") if r["arm"] == "P" else ("coa_phase", "polarization_angle")
        r["tr"], r["va"] = (np.mean([h[f"{p}circular_loss_{k}"] for k in ks], 0) for p in ("", "val_"))
        r["lr"], i, b = h["lr_used"], int(r["va"].argmin()), (len(h) if fresh else int(r["best_epoch"])) - 1
        noisy = r["clean"] == "False"
        share = (CHANCE - float(r["first1000"])) / (CHANCE - CEILING[r["arm"]]) if noisy else float("nan")
        n = len(h)
        q = [0, 39, 79, 119, 159, n - 1] if fresh else [0, 9, 19, 39, 59, n - 1]
        lines.append(f"| {r['arm']} | {r['trunk']} | {r['seed']} | {'noisy' if noisy else 'noise-free'} | "
                     f"{fmt(r['tr'][q])} | {fmt(r['va'][q])} | "
                     f"{r['va'][i]:.3f} @ {i + 1} | {r['va'][b]:.3f} @ {b + 1} | {r['va'][-1]:.3f} | {h['lr_used'][-1]:.1e} | "
                     f"{'' if not noisy else f'{100 * share:+.1f}%'} |")
        print(lines[-1])

    if fresh:
        cells = [(arm, t, "False") for t in TRUNKS for arm in "HMR"]
        fig, ax = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
    else:
        cells = [(arm, t, k) for arm in ARMS for k in ("False", "True") for t in TRUNKS]
        fig, ax = plt.subplots(4, 4, figsize=(15, 12), sharex=True, sharey=True)
    for p, (arm, trunk, clean) in zip(ax.flat, cells):
        for r in rows:
            if (r["arm"], r["trunk"], r["clean"]) == (arm, trunk, clean):
                e = np.arange(1, len(r["tr"]) + 1)
                p.plot(e, r["tr"], "--", c=COL[r["seed"]], lw=1)
                p.plot(e, r["va"], "-", c=COL[r["seed"]], lw=1.3, label=f"seed {r['seed']}")
                p.axvline(len(r["tr"]) if fresh else int(r["best_epoch"]), c=COL[r["seed"]], lw=0.6, ls=":")
        p.axhline(1, c="0.5", lw=0.8)
        p.set_title(f"{arm} × {trunk}, {'noise-free' if clean == 'True' else 'noisy'}", fontsize=10)
        if p.lines[:-1]:
            p.legend(fontsize=7, loc="lower left")
        else:
            p.text(0.5, 0.5, "not run", transform=p.transAxes, ha="center")
    fig.supxlabel("epoch")
    fig.supylabel("mean circular loss of the two periodic targets (solid: validation, dashed: training, dotted: scored epoch)", fontsize=7 if fresh else None)
    fig.tight_layout()
    save(fig, f"retrain_curves{tag}_{ts}")

    names = [f"{a}_{t}_s{s}" for t in TRUNKS for a in ARMS for s in (101, 202, 303)] + \
            [f"{a}_{t}_s101_clean" for t in TRUNKS for a in "HMR"]
    if fresh:
        names = [f"{a}_{t}_s{s}_fresh" for t in TRUNKS for a in "HMR" for s in (101, 202, 303)]
    fig, ax = plt.subplots(*((6, 3) if fresh else (5, 6)), figsize=(9, 17) if fresh else (16, 13.5), sharex=True, sharey=True)
    for p, n in zip(ax.flat, names):
        p.plot(z[f"{n}|true"], z[f"{n}|est"], ".", ms=1, c="k", alpha=0.35, rasterized=True)
        p.set_title(n, fontsize=9)
    fig.supxlabel("true angle (rad)")
    fig.supylabel("estimated angle (rad)")
    fig.tight_layout()
    save(fig, f"retrain_scatter{tag}_{ts}")

    (OUT / f"retrain_eval{tag}_trajectories_{ts}.md").write_text(
        f"# Retrain trajectories and share of the achievable margin\n\n**Generated**: {stamp}\n"
        f"**Script**: `retrain_trajectories.py` (auto-generated report, do not hand-edit).\n**Source**: `{src.name}` and each run's `history.csv`.\n\n"
        "Losses are the mean 1 − cos(error) of the two periodic targets; 1 is chance.\n"
        "Share = (1.571 − MAE) / (1.571 − ceiling) on the first 1,000 validation events, the ones the ceiling used.\n\n"
        f"| Arm | Trunk | Seed | Data | Training loss at epoch {'1/40/80/120/160/last' if fresh else '1/10/20/40/60/last'} | Validation loss at the same epochs | Lowest validation | At the scored epoch | Last | Final LR | Share |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(lines) +
        f"\n\nFigures: `retrain_curves{tag}_{ts}.{{png,pdf}}`, `retrain_scatter{tag}_{ts}.{{png,pdf}}`.\n")


if __name__ == "__main__":
    main()
