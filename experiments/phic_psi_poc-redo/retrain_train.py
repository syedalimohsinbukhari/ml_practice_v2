#!/usr/bin/env python
"""Train one run of the pre-registered retrain (``preregistration_retrain.md``).

    python experiments/phic_psi_poc-redo/retrain_train.py --arm R --trunk tcn --seed 101 [--clean]

Arms (what the two periodic outputs are trained on; every other head and setting is shared):
  H  phase of the H1 / L1 signal at merger                       (positive control)
  M  2φc ± 2ψ referenced at merger, two direct heads
  R  2φc ± 2ψ at the dataset's 20 Hz reference, two direct heads
  P  2φc ± 2ψ at 20 Hz, built from φc and ψ heads as in September, assignment corrected

``--clean`` trains and validates on the stored noise-free strain.
``--fresh`` is the exploratory arm of ``exploratory_fresh_noise.md``: every epoch each training signal gets
new noise (another training event's noise, random circular shift and sign, per detector), 200 epochs,
plateau patience 15. Validation data are the stored noisy events, unchanged.
M, R and P weight each combination by 1 where it is the observable one (2φc+2ψ for cos ι ≥ 0,
2φc−2ψ for cos ι < 0) and by sin²ι otherwise; H is unweighted.

The direct heads reuse the ``coa_phase`` (period 2π) and ``polarization_angle`` (period π) outputs:
their label columns are overwritten with the first target and half the second.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import yaml

from posthoc_common import HERE, ROOT

TWO_PI = 2 * np.pi
ARMS, TRUNKS = ("H", "M", "R", "P"), ("cnn_attention", "tcn")
HEADS = ["mchirp", "merger_time", "snr", "sky_position", "coa_phase", "polarization_angle", "inclination"]


def run_name(arm, trunk, seed, clean):
    return f"{arm}_{trunk}_s{seed}" + ("_clean" if clean else "")


def make_config(arm, trunk, seed, clean, epochs=80, max_samples=None):
    name = run_name(arm, trunk, seed, clean)
    return {
        "name": name, "run_dir": f"runs/phic_psi_retrain/{name}", "arm": arm, "clean": clean,
        "data": {"path": "combined_repackaged.hdf", "batch_size": 128, "max_samples": max_samples},
        "model": {"trunk": trunk, "trunk_cfg": {}, "heads": HEADS, "head_cfg": {"hidden_units": 64, "bounded": True}},
        "loss": {"mode": "poc" if arm == "P" else "baseline", "huber_delta": 1.0, "weighting": "uncertainty",
                 "snr_weight_alpha": None, "log_var_clamp": 3.0, "variance_penalty": 0.0,
                 "magnitude_penalty_lambda": 0.01, "well_constrained_combo": "combo_A", "sign_dependent_combo": True},
        "optim": {"lr": 1e-3, "warmup_epochs": 0,
                  "schedule": {"type": "plateau", "factor": 0.5, "patience": 5, "min_lr": 1e-6}},
        "train": {"epochs": epochs, "seed": seed, "deterministic_ops": False, "diagnostics_every_n": 10,
                  "checkpoint_every_n": 10, "scatter_subset": 1000, "early_stopping": False, "verbose": 2},
    }


def arm_angles(arm, params, split, targets):
    """The two target angles (rad, mod 2π) of an arm; P returns the 20 Hz combinations."""
    n = len(params)
    phic2, psi2 = 2 * params[:, 3], 2 * params[:, 4]
    phi, argc = targets[f"{split}_phi"][:n], targets[f"{split}_argC"][:n]
    if arm == "H":
        return (phic2 + phi + argc[:, 0]) % TWO_PI, (phic2 + phi + argc[:, 1]) % TWO_PI
    off = phi if arm == "M" else 0.0
    return (phic2 + psi2 + off) % TWO_PI, (phic2 - psi2 + off) % TWO_PI


def make_fresh(cfg):
    """Turn a config into its fresh-noise version."""
    cfg["name"] += "_fresh"
    cfg.update(fresh=True, run_dir=f"runs/phic_psi_retrain_fresh/{cfg['name']}")
    cfg["optim"]["schedule"]["patience"] = 15
    return cfg


def noise_mapper(noise):
    """Dataset map adding re-drawn noise; ``noise`` is (events, samples, detectors) of training-split noise."""
    import tensorflow as tf
    n, length, det = noise.shape
    with tf.device("/CPU:0"):
        flat = tf.constant(noise.transpose(2, 0, 1).reshape(-1))
    t = tf.range(length, dtype=tf.int64)[None, :, None]
    d = tf.range(det, dtype=tf.int64)[None, None, :]

    def add(x, *rest):
        shape = (tf.shape(x)[0], 1, det)
        ev = tf.random.uniform(shape, 0, n, tf.int64)
        shift = tf.random.uniform(shape, 0, length, tf.int64)
        sign = 2.0 * tf.cast(tf.random.uniform(shape, 0, 2, tf.int32), tf.float32) - 1.0
        return (x + sign * tf.gather(flat, (d * n + ev) * length + (t + shift) % length), *rest)

    return add


def load_split(cfg, split):
    import h5py
    with h5py.File(ROOT / cfg["data"]["path"], "r") as f:
        g, sl = f[split], slice(None, cfg["data"].get("max_samples"))
        k = "_waveform" if cfg["clean"] else ""
        x = np.stack([g["h1" + k][sl], g["l1" + k][sl]], -1).astype(np.float32)
        p = g["params"][sl]
    targets = np.load(HERE / "retrain_output" / "targets.npz")
    a, b = arm_angles(cfg["arm"], p, split, targets)
    labels = p.copy()
    if cfg["arm"] != "P":
        labels[:, 3], labels[:, 4] = a, b / 2
    return x, labels, p, (a, b)


def build_trainer(cfg):
    import keras
    import tensorflow as tf
    from gwml.models import build_model
    from trainer import SumDiffTrainer

    weighted = cfg["arm"] in ("M", "R")

    class RetrainTrainer(SumDiffTrainer):
        """SumDiffTrainer plus observable-combination weights for direct heads and norm telemetry."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            for h in self._SUMDIFF_SOURCE_HEADS:
                for s in ("mean", "std"):
                    self._combo_metrics[f"norm_{s}_{h}"] = keras.metrics.Mean(name=f"norm_{s}_{h}")

        def _baseline_total_loss(self, y_true, y_pred, sample_weight=None):
            raw = [y_pred[h] for h in self._SUMDIFF_SOURCE_HEADS]
            z1t, z1p, z2t, z2p, *_, cos_iota = self._build_combo_vectors(y_true, y_pred)
            if weighted:
                pos = tf.cast(cos_iota >= 0.0, tf.float32)
                w = self._w_iota_fn(cos_iota)
                w1, w2 = pos + (1 - pos) * w, (1 - pos) + pos * w
            else:
                w1 = w2 = tf.ones_like(cos_iota)
            total = self._magnitude_penalty(*raw) + self._other_heads_loss(y_true, y_pred, sample_weight)
            for h, t, p, w in (("coa_phase", z1t, z1p, w1), ("polarization_angle", z2t, z2p, w2)):
                s = self.log_vars[h]
                total += tf.exp(-s) * tf.reduce_mean(w * (1.0 - tf.reduce_sum(t * p, -1))) + s
            return total

        def _update_metrics(self, loss, y_true, y_pred):
            super()._update_metrics(loss, y_true, y_pred)
            for h in self._SUMDIFF_SOURCE_HEADS:
                n = tf.norm(y_pred[h], axis=-1)
                self._combo_metrics[f"norm_mean_{h}"].update_state(tf.reduce_mean(n))
                self._combo_metrics[f"norm_std_{h}"].update_state(tf.math.reduce_std(n))

    m, l = cfg["model"], cfg["loss"]
    base = build_model(m["trunk"], m["trunk_cfg"], m["head_cfg"], heads=m["heads"])
    t = RetrainTrainer(base, l, heads=m["heads"], mode=l["mode"], well_constrained_combo=l["well_constrained_combo"],
                       sign_dependent_combo=l["sign_dependent_combo"], magnitude_penalty_lambda=l["magnitude_penalty_lambda"])
    t.compile(optimizer=keras.optimizers.Adam(learning_rate=cfg["optim"]["lr"]))
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--trunk", choices=TRUNKS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="exploratory: new noise every epoch")
    ap.add_argument("--smoke", action="store_true", help="2 epochs on 512 events, separate run directory")
    a = ap.parse_args()
    if a.fresh and a.clean:
        ap.error("--fresh and --clean exclude each other")
    cfg = make_config(a.arm, a.trunk, a.seed, a.clean, *((2, 512) if a.smoke else (200,) if a.fresh else ()))
    if a.fresh:
        make_fresh(cfg)
    if a.smoke:
        cfg["run_dir"] = "runs/smoke/retrain_" + cfg["name"]

    sys.path.insert(0, str(ROOT))
    import keras
    import matplotlib
    matplotlib.use("Agg")
    from gwml.data.loader import make_dataset
    from gwml.data.transforms import TargetTransforms
    from gwml.training.train import _build_callbacks, create_run_dir

    class LogLR(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs["lr_used"] = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))

    keras.utils.set_random_seed(a.seed)
    run_dir = create_run_dir(cfg)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"run directory: {run_dir}", flush=True)
    x, y, _, _ = load_split(cfg, "training")
    xv, yv, _, _ = load_split(cfg, "validation")
    tr = TargetTransforms(heads=HEADS).fit(y)
    tr.to_json(run_dir / "transforms.json")
    b = cfg["data"]["batch_size"]
    t = build_trainer(cfg)
    if a.fresh:
        signal = load_split({**cfg, "clean": True}, "training")[0]
        ds = make_dataset(signal, y, tr, b, shuffle=True, seed=a.seed).map(noise_mapper(x - signal), num_parallel_calls=4).prefetch(4)
        del x, signal
    else:
        ds = make_dataset(x, y, tr, b, shuffle=True, seed=a.seed)
    t.fit(ds, validation_data=make_dataset(xv, yv, tr, b),
          epochs=cfg["train"]["epochs"], callbacks=[LogLR(), *_build_callbacks(cfg, run_dir, xv, yv, tr)], verbose=2)
    t.save_weights(run_dir / "final.weights.h5")
    print("DONE", run_dir)


if __name__ == "__main__":
    main()
