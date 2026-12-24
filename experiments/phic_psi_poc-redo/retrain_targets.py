#!/usr/bin/env python
"""Training targets for the pre-registered retrain (CPU, needs pycbc).

    ../ml-gw-search/.venv/bin/python experiments/phic_psi_poc-redo/retrain_targets.py

Writes ``retrain_output/targets.npz``: for each split, Φ = template phase at merger for φc = 0,
and arg C_H1, arg C_L1 (detector response phase; see ``ceiling_prepare.py``).  Control: on the first
1,000 validation events these must equal what the ceiling calculation used.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool

import h5py
import numpy as np

from ceiling_prepare import HERE, ROOT, antenna, merger_phase

OUT = HERE / "retrain_output"


def _antenna(a):
    return antenna(*a)


def main():
    OUT.mkdir(exist_ok=True)
    res = {}
    with h5py.File(ROOT / "combined_repackaged.hdf") as f, Pool(30) as pool:
        for split in ("training", "validation"):
            p = f[split]["params"][()]
            q = p[:, 1]
            m1 = p[:, 0] * (1 + q) ** 0.2 / q ** 0.6
            phi = np.array(pool.map(merger_phase, np.column_stack([m1, q * m1]), chunksize=64))
            parts = np.array_split(np.arange(len(p)), 60)
            sky = np.concatenate(pool.map(_antenna, [(p[i, 6], p[i, 5], p[i, 7]) for i in parts]))
            c = np.cos(p[:, 2])
            F = (sky[..., 0] - 1j * sky[..., 1]) * np.exp(2j * p[:, 4])[:, None]
            C = ((1 + c) ** 2 / 4)[:, None] * F + ((1 - c) ** 2 / 4)[:, None] * np.conj(F)
            res[f"{split}_phi"], res[f"{split}_argC"] = phi, np.angle(C)
    ref = np.load(HERE / "ceiling_output" / "inputs.npz")["ev_phase"]
    d = np.abs(np.exp(1j * res["validation_phi"][: len(ref)]) - np.exp(1j * ref)).max()
    assert d < 1e-6, d
    np.savez_compressed(OUT / "targets.npz", **res)
    print("targets written; agreement with ceiling inputs", d)


if __name__ == "__main__":
    main()
