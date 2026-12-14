"""Redraw the scalar-head scatter figures of one ``analyse_predictions.py`` run, without rerunning the analysis.

That script saved only summary CSVs, so the figures need the raw predictions once more.

  dump  (GPU machine) -- reuses ``analyse_predictions.analyse_run`` to run inference and writes
        ``analysis_output/scalar_predictions_<ts>.npz`` for ``mchirp``, ``merger_time`` and ``snr``.
  plot  (CPU) -- reads that file and rewrites ``analysis_output/scatter_<head>_<ts>.{png,pdf}``.

Positive control: both stages compare R² and MAE with ``scalar_heads_<ts>.csv`` from the original run and stop
on any difference, so a figure can only be rewritten from predictions that reproduce the published numbers.

Usage (from the repository root)::

    python experiments/phic_psi_poc-redo/replot_scalar_scatter.py dump
    python experiments/phic_psi_poc-redo/replot_scalar_scatter.py plot
    python experiments/phic_psi_poc-redo/scripts/sync_paper_assets.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyse_predictions import CONFIGS, SCALAR_AXES, analyse_run, plot_scalar_scatter, scalar_stats, update_style

RUN_TS = "20261019_125442"  # the analysis run whose figures the paper uses
OUT_DIR = HERE / "analysis_output"
DUMP = OUT_DIR / f"scalar_predictions_{RUN_TS}.npz"
TOLERANCE = 1e-3


def published_stats() -> dict[tuple[str, str], tuple[float, float]]:
    with open(OUT_DIR / f"scalar_heads_{RUN_TS}.csv", newline="") as handle:
        return {(r["model"], r["head"]): (float(r["r2"]), float(r["mae"])) for r in csv.DictReader(handle)}


def checked_stats(published, label: str, head: str, true: np.ndarray, pred: np.ndarray) -> dict:
    stats = scalar_stats(true, pred)
    r2, mae = published[label, head]
    if abs(stats["r2"] - r2) > TOLERANCE or abs(stats["mae"] - mae) > TOLERANCE * max(1.0, abs(mae)):
        sys.exit(f"{label} / {head}: R²={stats['r2']:.4f}, MAE={stats['mae']:.4f}, "
                 f"but the {RUN_TS} run recorded R²={r2:.4f}, MAE={mae:.4f}. Wrong checkpoint or data; nothing written.")
    return stats


def dump() -> None:
    published, arrays = published_stats(), {}
    for label, config in CONFIGS.items():
        result = analyse_run(label, config)
        if not result:
            sys.exit(f"{label}: no result; nothing written")
        for head in SCALAR_AXES:
            true, pred = np.ravel(result["_true"][head]), np.ravel(result["_pred"][head])
            checked_stats(published, label, head, true, pred)
            arrays[f"{label}|{head}|true"], arrays[f"{label}|{head}|pred"] = true, pred
    np.savez_compressed(DUMP, **arrays)
    print(f"Dumped: {DUMP}")


def plot() -> None:
    if not DUMP.is_file():
        sys.exit(f"{DUMP} not found: run the 'dump' stage on the GPU machine first")
    update_style()
    published, data = published_stats(), np.load(DUMP)
    for head in SCALAR_AXES:
        per_model = {}
        for label in CONFIGS:
            true, pred = data[f"{label}|{head}|true"], data[f"{label}|{head}|pred"]
            per_model[label] = (true, pred, checked_stats(published, label, head, true, pred))
        stem = OUT_DIR / f"scatter_{head}_{RUN_TS}"
        plot_scalar_scatter(per_model, head, stem.with_suffix(".png"), stem.with_suffix(".pdf"))
        print(f"Plot: {stem}.{{png,pdf}}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["dump", "plot"])
    {"dump": dump, "plot": plot}[parser.parse_args().stage]()
