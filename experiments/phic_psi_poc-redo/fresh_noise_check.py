#!/usr/bin/env python
"""Check that the noise re-drawn by ``retrain_train.py --fresh`` matches the stored training noise.

    CUDA_VISIBLE_DEVICES= python experiments/phic_psi_poc-redo/fresh_noise_check.py

CPU only. Output: retrain_output/retrain_eval_fresh_noise_check_<ts>.{log,md}
"""

import keras
import numpy as np
import tensorflow as tf

from posthoc_common import HERE, start
from retrain_train import load_split, make_config, noise_mapper

N, M = 2000, 512


def main():
    ts, stamp = start(HERE / "retrain_output", "retrain_eval_fresh_noise_check")
    keras.utils.set_random_seed(0)
    cfg = make_config("H", "cnn_attention", 0, False, max_samples=N)
    strain, signal = load_split(cfg, "training")[0], load_split({**cfg, "clean": True}, "training")[0]
    noise = strain - signal
    zero = tf.zeros((M,) + noise.shape[1:])
    add = noise_mapper(noise)
    a, b = add(zero, 0)[0].numpy(), add(zero, 0)[0].numpy()

    # every drawn row must be one stored row of the same detector, circularly shifted, up to sign
    tag = np.arange(4 * 4096 * 2, dtype=np.float32).reshape(2, 4, 4096).transpose(1, 2, 0) + 1
    t = np.abs(noise_mapper(tag)(tf.zeros((64, 4096, 2)), 0)[0].numpy())
    rows = all(any(np.array_equal(np.roll(t[i, :, d], -int(t[i, :, d].argmin())), tag[e, :, d]) for e in range(4))
               for i in range(64) for d in range(2))

    def bands(z):
        return (np.abs(np.fft.rfft(z, axis=1)) ** 2).mean((0, 2))[1:2049].reshape(16, -1).mean(1)

    ratio = bands(a) / bands(noise)
    corr = [float(np.corrcoef(a.ravel(), z.ravel())[0, 1]) for z in (b, noise[:M])]
    checks = [
        ("each drawn row is one stored row of its own detector, shifted and signed", rows, rows),
        ("standard deviation, drawn / stored", f"{a.std():.3f} / {noise.std():.3f}", abs(a.std() / noise.std() - 1) < 0.01),
        ("power ratio drawn / stored, 16 bands", f"{ratio.min():.3f} to {ratio.max():.3f}", np.abs(ratio - 1).max() < 0.03),
        ("correlation between two draws", f"{corr[0]:+.5f}", abs(corr[0]) < 0.005),
        ("correlation with the event's own noise", f"{corr[1]:+.5f}", abs(corr[1]) < 0.005),
    ]
    lines = [f"| {n} | {v} | {'PASS' if ok else 'FAIL'} |" for n, v, ok in checks]
    print("\n".join(lines))
    (HERE / "retrain_output" / f"retrain_eval_fresh_noise_check_{ts}.md").write_text(
        f"# Check of the re-drawn training noise\n\n**Generated**: {stamp}\n"
        f"**Script**: `fresh_noise_check.py` (auto-generated report, do not hand-edit).\n"
        f"**Setup**: first {N} training events as the noise pool, {M} drawn events, seed 0.\n\n| Check | Value | Verdict |\n|---|---|---|\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
