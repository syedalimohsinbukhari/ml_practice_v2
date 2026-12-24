#!/usr/bin/env python
"""Inputs for ``ceiling_posterior.py``: whitened templates and a sky table (CPU, needs pycbc).

Templates are IMRPhenomD at ι = 0, φc = 0, made with the generator's own settings and whitening
(``ml-gw-search/mlgwsc-1/{gen,apply}.py``: f_lower 20 Hz, aLIGOZeroDetHighPower, 0.25 s filter),
merger placed at 1.7 s of the 2 s window.  ``w = h₊ + i h×``; a detector then sees
    h = Re[ e^{2iφc} ( p (F₊−iF×) + m (F₊+iF×) ) w ],  p = (1+c)²/4, m = (1−c)²/4, c = cos ι,
with F₊−iF× ∝ e^{2iψ}.  Both sign conventions are asserted numerically below.

    ../ml-gw-search/.venv/bin/python experiments/phic_psi_poc-redo/ceiling_prepare.py [n_events] [n_bank]

Writes ``ceiling_output/inputs.npz`` (large, git-ignored, reproducible from this script, seed 20261224).
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT.parent / "ml-gw-search" / "mlgwsc-1"))

DT, N, NF = 1 / 2048, 4096, 512
T_REF = 1.7
SEED = 20261224


def _psd():
    import pycbc.psd
    from apply import regularize_psd
    n = N + NF
    p = pycbc.psd.analytical.aLIGOZeroDetHighPower(n // 2 + 1, 1 / (DT * n), 20.0)
    return regularize_psd(p, 20.0)


def template(m, coa=0.0, iota=0.0):
    from apply import whiten
    from pycbc.waveform import get_td_waveform
    hp, hc = get_td_waveform(approximant="IMRPhenomD", mass1=max(m), mass2=min(m), coa_phase=coa,
                             inclination=iota, delta_t=DT, f_lower=20.0)
    t = hp.sample_times.numpy()
    n = N + NF
    t0 = T_REF + NF * DT / 2
    frac = t[0] + t0
    i0 = int(np.floor(frac / DT))
    sub = frac / DT - i0
    out = np.zeros((2, n))
    for j, h in enumerate((hp.numpy(), hc.numpy())):
        # sub-sample shift so that t = 0 sits exactly at t0
        L = 2 * n if len(h) < n else 2 * len(h)
        H = np.fft.rfft(h, L) * np.exp(-2j * np.pi * np.fft.rfftfreq(L) * sub)
        h = np.fft.irfft(H, L)[: len(h) + 1]
        a, b = max(i0, 0), min(i0 + len(h), n)
        out[j, a:b] = h[a - i0: b - i0]
    out = out / np.abs(out).max()
    w = whiten(out, delta_t=DT, segment_duration=0.5, max_filter_duration=NF * DT, psd=[_P, _P],
               low_frequency_cutoff=20.0)
    w = w[0] + 1j * w[1]
    return (w / np.sqrt(np.sum(np.abs(w) ** 2) / 2)).astype(np.complex64)


def merger_phase(m):
    """arg(h₊ + i h×) at t = 0 (the merger-time label) for ι = 0, φc = 0, before whitening."""
    from pycbc.waveform import get_td_waveform
    hp, hc = get_td_waveform(approximant="IMRPhenomD", mass1=max(m), mass2=min(m), coa_phase=0.0,
                             inclination=0.0, delta_t=DT, f_lower=20.0)
    t = hp.sample_times.numpy()
    i = np.searchsorted(t, 0.0)
    ph = np.unwrap(np.angle(hp.numpy()[i - 3:i + 3] + 1j * hc.numpy()[i - 3:i + 3]))
    return np.interp(0.0, t[i - 3:i + 3], ph)


def _init():
    global _P
    _P = _psd()


def antenna(ra, dec, gps):
    from pycbc.detector import Detector
    out = []
    for name in ("H1", "L1"):
        D = Detector(name)
        F = np.array([D.antenna_pattern(r, d, 0.0, t)[:2] for r, d, t in zip(ra, dec, gps)])
        tau = np.array([D.time_delay_from_earth_center(r, d, t) for r, d, t in zip(ra, dec, gps)])
        out.append(np.column_stack([F, tau]))
    return np.stack(out, 1).astype(np.float64)  # (n, det, [F+, Fx, delay])


def main():
    n_ev = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    n_bank = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    rng = np.random.default_rng(SEED)
    _init()

    from pycbc.detector import Detector
    D = Detector("H1")
    f0, x0 = D.antenna_pattern(1.0, 0.3, 0.0, 1.245e9)[:2]
    f1, x1 = D.antenna_pattern(1.0, 0.3, 0.7, 1.245e9)[:2]
    assert abs((f1 - 1j * x1) - (f0 - 1j * x0) * np.exp(1.4j)) < 1e-9, "ψ convention"
    a, b = template((35, 25)), template((35, 25), coa=0.7)
    assert np.max(np.abs(b - a * np.exp(1.4j))) < 1e-3 * np.max(np.abs(a)), "φc convention"
    print("sign conventions: PASS")

    with h5py.File(ROOT / "combined_repackaged.hdf") as f:
        g = f["validation"]
        p = g["params"][:n_ev]
        strain = np.stack([g["h1"][:n_ev], g["l1"][:n_ev]], 1)
        clean = np.stack([g["h1_waveform"][:n_ev], g["l1_waveform"][:n_ev]], 1)
    mc, q = p[:, 0], p[:, 1]
    m1 = mc * (1 + q) ** 0.2 / q ** 0.6
    ev_m = np.column_stack([m1, q * m1])
    bank_m = np.sort(rng.uniform(10, 50, (n_bank, 2)), 1)[:, ::-1]
    with Pool(30, _init) as pool:
        ev_t = np.array(pool.map(template, ev_m, chunksize=16))
        bank_t = np.array(pool.map(template, bank_m, chunksize=64))
        ev_ph = np.array(pool.map(merger_phase, ev_m, chunksize=16))
        bank_ph = np.array(pool.map(merger_phase, bank_m, chunksize=64))
    ns = 100_000
    ra, dec = rng.uniform(0, 2 * np.pi, ns), np.arcsin(rng.uniform(-1, 1, ns))
    sky = antenna(ra, dec, np.full(ns, 1.245e9))
    ev_sky = antenna(p[:, 6], p[:, 5], p[:, 7])
    out = HERE / "ceiling_output"
    out.mkdir(exist_ok=True)
    np.savez(out / "inputs.npz", params=p, strain=strain, clean=clean, noise_std=(strain - clean).std(),
             ev_templates=ev_t, bank_templates=bank_t, bank_masses=bank_m, ev_phase=ev_ph, bank_phase=bank_ph, ev_sky=ev_sky, sky=sky)
    print("saved", {k: v.shape for k, v in dict(ev=ev_t, bank=bank_t, sky=sky).items()})


if __name__ == "__main__":
    main()
