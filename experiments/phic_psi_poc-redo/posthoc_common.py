"""Shared helpers for the post-audit evaluation scripts (2026-12-23).

Used by ``combo_bootstrap.py`` and ``inclination_cos_eval.py``: console tee, loading
and predicting each of the four analysed Round-1 runs one at a time (freeing each
model before the next, per CLAUDE.md), and a label-permutation bootstrap.
"""

from __future__ import annotations

import gc
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

CONFIGS = {
    "poc_a": HERE / "config_baseline.yaml",
    "poc_b": HERE / "config_poc.yaml",
    "tcn": HERE / "config_tcn.yaml",
    "cnn_attention": HERE / "config_cnn_attention.yaml",
}

# Individual-head ang_MAE from bootstrap_output/bootstrap_ang_mae_20260916_113955.md,
# used to confirm the same checkpoints and decoding are being read.
REFERENCE_ANG_MAE = {
    "poc_a": {"coa_phase": 1.5736, "polarization_angle": 0.7850},
    "poc_b": {"coa_phase": 1.5716, "polarization_angle": 0.7837},
    "tcn": {"coa_phase": 1.5853, "polarization_angle": 0.7881},
    "cnn_attention": {"coa_phase": 1.5936, "polarization_angle": 0.7779},
}
REPRO_TOL = 5e-4

N_SAMPLES = 5000
N_BOOTSTRAP = 10_000
BATCH = 256


class Tee:
    def __init__(self, path):
        self.stdout = sys.stdout
        self.file = open(path, "w", buffering=1)

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def start(out_dir: Path, prefix: str) -> tuple[str, str]:
    """Create the output dir, tee stdout to ``<prefix>_<ts>.log``; return (ts, ISO stamp)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    ts = now.strftime("%Y%m%d_%H%M%S")
    stamp = now.strftime("%Y-%m-%d %H:%M %z")
    stamp = stamp[:-2] + ":" + stamp[-2:]
    sys.stdout = Tee(out_dir / f"{prefix}_{ts}.log")
    return ts, stamp


def predict_run(config_path: Path) -> dict:
    """Load one run's best weights, predict the validation split, free the model.

    Returns physical-unit predictions and truths for every active head, plus the
    run directory.
    """
    import tensorflow as tf
    from gwml.data.loader import load_arrays
    from gwml.data.transforms import TargetTransforms
    from gwml.training.train import latest_run_dir, load_config
    from train_poc import build_sumdiff_trainer

    cfg = load_config(str(config_path))
    run_dir = latest_run_dir(cfg)
    weights = run_dir / "best.weights.h5"
    if not weights.exists():
        raise FileNotFoundError(f"no best.weights.h5 at {run_dir}")

    strain, params = load_arrays(cfg["data"]["path"], "validation", max_samples=N_SAMPLES)
    transforms = TargetTransforms.from_json(run_dir / "transforms.json")

    trainer = build_sumdiff_trainer(cfg)
    trainer(strain[:1])
    trainer.load_weights(str(weights))
    raw = trainer.predict(strain, batch_size=BATCH, verbose=0)
    pred = transforms.inverse(raw)
    true = transforms.physical_targets(params)

    del trainer, raw, strain
    tf.keras.backend.clear_session()
    gc.collect()
    return {"run_dir": str(run_dir), "pred": pred, "true": true}


def wrap(x: np.ndarray, period: float) -> np.ndarray:
    return (x + period / 2) % period - period / 2


def ang_mae(true: np.ndarray, pred: np.ndarray, period: float) -> float:
    return float(np.mean(np.abs(wrap(pred - true, period))))


def circ_r(angles: np.ndarray, period: float = 2 * np.pi) -> float:
    th = angles * 2 * np.pi / period
    return float(np.hypot(np.mean(np.sin(th)), np.mean(np.cos(th))))


def permutation_test(true, pred, metric, n_boot=N_BOOTSTRAP, seed=42) -> dict:
    """One-sided test: is ``metric(true, pred)`` lower than under shuffled labels?

    p uses the (k+1)/(B+1) convention, so it is never reported as exactly 0.
    """
    rng = np.random.default_rng(seed)
    obs = metric(true, pred)
    null = np.array([metric(true[rng.permutation(len(true))], pred) for _ in range(n_boot)])
    k = int(np.sum(null <= obs))
    sd = float(null.std())
    return {
        "observed": float(obs),
        "null_mean": float(null.mean()),
        "null_std": sd,
        "z": float((null.mean() - obs) / sd) if sd > 0 else 0.0,
        "p": (k + 1) / (n_boot + 1),
        "n": int(len(true)),
    }


def repro_check(label: str, pred: dict, true: dict) -> tuple[bool, str]:
    """Reproduction check of the individual-head ang_MAE against the 2026-09-16 report."""
    msgs, ok = [], True
    for head, period in (("coa_phase", 2 * np.pi), ("polarization_angle", np.pi)):
        got = ang_mae(np.ravel(true[head]), np.ravel(pred[head]), period)
        ref = REFERENCE_ANG_MAE[label][head]
        good = abs(got - ref) <= REPRO_TOL
        ok &= good
        msgs.append(f"{head} {got:.4f} vs {ref:.4f} {'ok' if good else 'MISMATCH'}")
    return ok, "; ".join(msgs)
