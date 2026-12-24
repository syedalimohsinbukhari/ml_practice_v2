#!/usr/bin/env python
"""How well could *any* method recover 2φc ± 2ψ on this dataset?  A Bayes-optimal ceiling.

For each validation event the exact posterior is computed by importance sampling, using the
dataset's own strain, noise, waveform model and parameter priors.  The best possible point estimate
of an angle under the circular loss 1 − cos Δ is the direction of the posterior mean of e^{iA};
no network trained on this strain can beat it on average.

Cases (what the estimator is told besides the strain):
* ``mass+sky known``  — masses and sky position given (most generous);
* ``mass known``      — masses given, sky unknown;
* ``sky known``       — sky given, masses unknown;
* ``nothing known``   — the actual regression task.

The target is the observable combination of each event: 2φc+2ψ where cos ι ≥ 0, 2φc−2ψ where
cos ι < 0 (``combo_sweep.py``), estimated as a poc-mode network with the correct assignment would:
the 2φc+2ψ estimate is optimised for cos ι ≥ 0 events only, and conversely.

Three targets are scored, all from the same posterior:
* ``20 Hz combo``  — the dataset's labels, φc referenced at 20 Hz;
* ``merger combo`` — the same combination plus the template phase at merger, Φ(m1, m2);
* ``H1 phase``     — the phase of the H1 signal at merger, 2φc + Φ + arg C_H1; needs no sky or
  polarization knowledge, so it is the positive-control target.

Method.  φc is marginalised analytically (ln I0).  Arrival time and template are proposed from the
matched-filter output of either detector; sky, ψ, ι and network SNR from their priors
(ι ~ U[0, 2π), SNR ~ U[7, 15], masses ~ U[10, 50]² M☉, merger time ~ U[1.6, 1.8] s).

Noise.  The whitening leaves the noise quieter below 25 Hz and empty below 20 Hz, so the likelihood
uses the noise spectrum measured on the training split rather than a flat one.  This matters because
φc is referenced at 20 Hz.

Controls (verdicts untrusted unless all pass):
* labels against the stored noise-free strain: the 2φc read back through this pipeline, given all
  other labels and one common time shift of at most ±1 sample (the generator slices on the sample
  grid), must match the label (median error < 0.05 rad);
* high SNR: at SNR 40 with masses and sky known, face-on events (abs cos ι > 0.9) must be
  recovered to < 0.15 rad mean error;
* calibration: the achieved mean cos Δ must equal the posterior's own prediction of it
  (abs z < 3) in every case;
* convergence: two independent halves of the samples must agree.

Usage (GPU; run ``ceiling_prepare.py`` first):
    python experiments/phic_psi_poc-redo/ceiling_posterior.py [n_events] [log2_samples]

Output: ceiling_output/ceiling_<timestamp>.{log,md}, ceiling_events_<timestamp>.npz
"""

from __future__ import annotations

import sys
import time

import numpy as np
import tensorflow as tf

from posthoc_common import HERE, ang_mae, permutation_test, start

OUT_DIR = HERE / "ceiling_output"
UP, FS, N = 8, 2048 * 8, 4096
HALF = 2048                      # ± lag window in upsampled samples (0.125 s)
T_REF, T_LO, T_HI = 1.7, 1.6, 1.8
KEEP = 2048                      # templates kept per event after the coarse stage
BETA = 0.8                       # proposal tempering
POOL = 2 * int(0.0105 * FS) + 1  # H1–L1 light travel time
TWO_PI = 2 * np.pi
SEED = 20261224
A0 = 31.748                      # stored strain norm per unit network SNR (measured on the clean strain)
CASES = ("mass+sky known", "mass known", "sky known", "nothing known")


@tf.function(reduce_retracing=True)
def matched_filter(D, U):
    """z_i,k(lag) on the upsampled ± window. D: (2, N), U: (K, N) spectra."""
    X = D[:, None, :] * tf.math.conj(U)[None]
    z0 = tf.zeros((2, tf.shape(U)[0], N * (UP - 1)), tf.complex64)
    X = tf.concat([X[..., : N // 2], z0, X[..., N // 2:]], -1)
    z = tf.signal.ifft(X) * UP
    return tf.concat([z[..., -HALF:], z[..., : HALF + 1]], -1)


@tf.function(reduce_retracing=True)
def coarse(D, U, g):
    X = D[:, None, :] * tf.math.conj(U)[None]
    z = tf.signal.ifft(X)
    h = HALF // UP
    a = tf.abs(tf.concat([z[..., -h:], z[..., : h + 1]], -1)) ** 2 / g[None, :, None]
    p = POOL // UP + 2
    p += 1 - p % 2
    m = tf.nn.max_pool1d(a[1][..., None], p, 1, "SAME")[..., 0]
    return 0.5 * tf.reduce_max(a[0] + m, -1)


def noise_spectrum(n=4000):
    """Relative noise power per FFT bin, from training-split noise; inf below 20 Hz (no signal used)."""
    import h5py
    from posthoc_common import ROOT
    with h5py.File(ROOT / "combined_repackaged.hdf") as f:
        g = f["training"]
        x = np.concatenate([g[f"{d}"][:n] - g[f"{d}_waveform"][:n] for d in ("h1", "l1")])
    S = np.zeros(N)
    for i in range(0, len(x), 500):
        S += np.sum(np.abs(np.fft.fft(x[i:i + 500], axis=1)) ** 2, 0)
    S /= len(x) * N
    S[np.abs(np.fft.fftfreq(N, 1 / 2048)) < 20.0] = np.inf
    return S


def log_i0(x):
    return tf.math.log(tf.math.bessel_i0e(x)) + x


@tf.function(reduce_retracing=True)
def sample(z, g, off, sky, rho_lo, rho_hi, n):
    """Importance-sample one event; returns summed weights and weighted unit vectors (2 halves)."""
    K, T = tf.shape(z)[1], tf.shape(z)[2]
    a = tf.abs(z) ** 2 / g[None, :, None]              # g: template norm² under the noise spectrum
    m = tf.nn.max_pool1d(a[..., None][0], POOL, 1, "SAME")[..., 0]
    m1 = tf.nn.max_pool1d(a[..., None][1], POOL, 1, "SAME")[..., 0]
    S = 0.5 * BETA * tf.stack([a[0] + m1, a[1] + m])
    lq = tf.cast(tf.reshape(S, (2, -1)), tf.float64)
    lq -= tf.reduce_logsumexp(lq, -1, keepdims=True)
    cdf = tf.cumsum(tf.exp(lq), axis=-1)
    u = tf.sort(tf.random.uniform((2, n // 2), dtype=tf.float64), axis=-1) * cdf[:, -1:]
    idx = tf.minimum(tf.searchsorted(cdf, u), K * T - 1)
    idx = tf.reshape(idx, [-1])
    det = tf.concat([tf.zeros(n // 2, tf.int32), tf.ones(n // 2, tf.int32)], 0)
    # sorted draws: shuffle so that the two halves are exchangeable
    perm = tf.random.shuffle(tf.range(n))
    idx, det = tf.gather(idx, perm), tf.gather(det, perm)
    k, l = idx // T, idx % T

    s = tf.gather(sky, tf.random.uniform((n,), 0, tf.shape(sky)[0], tf.int32))
    delay = s[:, :, 2]
    lag_i = tf.cast(l - HALF, tf.float32) / FS
    t_geo = lag_i - tf.gather(delay, det, batch_dims=1)
    lag = tf.cast(tf.round((t_geo[:, None] + delay) * FS), tf.int32) + HALF
    ok = tf.reduce_all((lag >= 0) & (lag < T), 1) & (t_geo > T_LO - T_REF) & (t_geo < T_HI - T_REF)
    lag = tf.clip_by_value(lag, 0, T - 1)
    flat = k[:, None] * T + lag
    zz = tf.stack([tf.gather(tf.reshape(z[i], [-1]), flat[:, i]) for i in (0, 1)], 1)
    q = 0.5 * sum(tf.exp(tf.gather(lq[i], flat[:, i])) for i in (0, 1))

    c = tf.cos(tf.random.uniform((n,), 0, TWO_PI))
    psi2 = tf.random.uniform((n,), 0, TWO_PI)          # 2ψ
    rho = tf.random.uniform((n,), rho_lo, rho_hi)
    F = tf.complex(s[:, :, 0], -s[:, :, 1])
    rot = tf.exp(tf.complex(0.0, psi2))[:, None]
    p = tf.cast((1 + c) ** 2 / 4, tf.complex64)[:, None]
    mm = tf.cast((1 - c) ** 2 / 4, tf.complex64)[:, None]
    C = p * F * rot + mm * tf.math.conj(F * rot)
    norm = tf.sqrt(tf.reduce_sum(tf.abs(C) ** 2, 1))
    kk = tf.reduce_sum(tf.math.conj(C) * zz, 1) * tf.cast(rho / norm, tf.complex64)
    ak = tf.abs(kk)
    lw = tf.cast(log_i0(ak) - rho ** 2 * tf.gather(g, k) / 2, tf.float64) - tf.math.log(q)
    lw = tf.where(ok, lw, tf.constant(-np.inf, tf.float64))
    top = tf.reduce_max(lw)
    w = tf.exp(lw - top)
    r = tf.cast(tf.math.bessel_i1e(ak) / tf.math.bessel_i0e(ak), tf.float64)
    phi2 = tf.cast(tf.math.angle(kk), tf.float64)
    psi2 = tf.cast(psi2, tf.float64)
    pos = tf.cast(c >= 0, tf.float64)
    ph_m = tf.gather(off, k)
    ph_h = tf.cast(tf.math.angle(C[:, 0]), tf.float64)
    out = []
    for h in (slice(0, n // 2), slice(n // 2, n)):
        wh, rh = w[h], r[h]
        A, B, ph = phi2[h] + psi2[h], phi2[h] - psi2[h], pos[h]
        Am, Bm, H = A + ph_m[h], B + ph_m[h], phi2[h] + ph_m[h] + ph_h[h]
        out.append(tf.stack([
            tf.reduce_sum(wh), tf.reduce_sum(wh ** 2), tf.reduce_sum(wh * ph),
            tf.reduce_sum(wh * ph * rh * tf.cos(A)), tf.reduce_sum(wh * ph * rh * tf.sin(A)),
            tf.reduce_sum(wh * (1 - ph) * rh * tf.cos(B)), tf.reduce_sum(wh * (1 - ph) * rh * tf.sin(B)),
            tf.reduce_sum(wh * ph * rh * tf.cos(Am)), tf.reduce_sum(wh * ph * rh * tf.sin(Am)),
            tf.reduce_sum(wh * (1 - ph) * rh * tf.cos(Bm)), tf.reduce_sum(wh * (1 - ph) * rh * tf.sin(Bm)),
            tf.reduce_sum(wh * rh * tf.cos(H)), tf.reduce_sum(wh * rh * tf.sin(H)),
        ]))
    tail = tf.reduce_sum(tf.where(k >= K // 2, w, tf.zeros_like(w))) / tf.reduce_sum(w)
    return tf.stack(out), top, tail


def run_case(strain, U_ev, U_bank, off_ev, off_bank, sky_ev, sky, case, rho, n, S):
    """Loop over events; returns dict of per-event arrays."""
    res = {k: [] for k in ("EA", "EB", "ppos", "ess", "EA1", "EA2", "EB1", "EB2", "tail", "MA", "MB", "H")}
    iS = tf.constant(1 / S, tf.float32)
    norm = lambda U: A0 ** 2 * tf.reduce_sum(tf.abs(U) ** 2 * iS, -1) / (2 * N)
    g_ev, g_bank = norm(U_ev), norm(U_bank)
    for e in range(len(strain)):
        D = tf.signal.fft(tf.cast(strain[e], tf.complex64)) * tf.cast(A0 * iS, tf.complex64)
        if case in ("mass+sky known", "mass known"):
            U, g, off = U_ev[e: e + 1], g_ev[e: e + 1], off_ev[e: e + 1]
        else:
            sel = tf.math.top_k(coarse(D, U_bank, g_bank), KEEP).indices
            U, g, off = tf.gather(U_bank, sel), tf.gather(g_bank, sel), tf.gather(off_bank, sel)
        z = matched_filter(D, U)
        sk = sky_ev[e: e + 1] if case in ("mass+sky known", "sky known") else sky
        o, _, tail = sample(z, g, off, sk, rho[0], rho[1], n)
        o = o.numpy()
        t = o.sum(0)
        res["EA"].append((t[3] + 1j * t[4]) / t[0])
        res["EB"].append((t[5] + 1j * t[6]) / t[0])
        res["ppos"].append(t[2] / t[0])
        for key, j in (("MA", 7), ("MB", 9), ("H", 11)):
            res[key].append((t[j] + 1j * t[j + 1]) / t[0])
        res["ess"].append(t[0] ** 2 / t[1])
        res["tail"].append(float(tail))
        for h in (0, 1):
            res[f"EA{h + 1}"].append((o[h, 3] + 1j * o[h, 4]) / o[h, 0])
            res[f"EB{h + 1}"].append((o[h, 5] + 1j * o[h, 6]) / o[h, 0])
    return {k: np.array(v) for k, v in res.items()}


def summarise(r, cosi, A, B):
    pos = cosi >= 0
    est = np.where(pos, np.angle(r["EA"]), np.angle(r["EB"])) % TWO_PI
    tru = np.where(pos, A, B) % TWO_PI
    cd = np.cos(est - tru)
    pred = np.abs(r["EA"]) + np.abs(r["EB"])       # posterior expectation of cos Δ per event
    d = cd - pred
    h1 = np.where(pos, np.angle(r["EA1"]), np.angle(r["EB1"]))
    h2 = np.where(pos, np.angle(r["EA2"]), np.angle(r["EB2"]))
    err = np.abs((est - tru + np.pi) % TWO_PI - np.pi)
    face, edge = np.abs(cosi) > 0.9, np.abs(cosi) <= 0.5
    return {
        "est": est, "true": tru, "mae": err.mean(), "mae_se": err.std() / np.sqrt(len(err)),
        "cos": cd.mean(), "pred_cos": pred.mean(), "calib_z": d.mean() / (d.std() / np.sqrt(len(d))),
        "perm": permutation_test(tru, est, lambda t, p: ang_mae(t, p, TWO_PI)),
        "face": err[face].mean(), "edge": err[edge].mean(), "n_face": int(face.sum()), "n_edge": int(edge.sum()),
        "sign_acc": np.mean((r["ppos"] > 0.5) == pos), "ess": np.percentile(r["ess"], [5, 50]),
        "halves": float(np.mean(np.cos(h1 - h2))), "tail": float(np.median(r["tail"])),
    }


def score(est, tru, pred_cos):
    err = np.abs((est - tru + np.pi) % TWO_PI - np.pi)
    d = np.cos(est - tru) - pred_cos
    return {"mae": err.mean(), "se": err.std() / np.sqrt(len(err)), "cos": np.cos(est - tru).mean(),
            "pred": pred_cos.mean(), "z": d.mean() / (d.std() / np.sqrt(len(d)))}


def main():
    n_ev = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    n = 2 ** (int(sys.argv[2]) if len(sys.argv) > 2 else 21)
    tf.keras.utils.set_random_seed(SEED)
    ts, stamp = start(OUT_DIR, "ceiling")
    print(f"Recoverability ceiling — {stamp}; events {n_ev}, samples per event {n}")
    d = np.load(OUT_DIR / "inputs.npz")
    p = d["params"][:n_ev]
    n_ev = len(p)
    strain, clean = d["strain"][:n_ev].astype(np.float32), d["clean"][:n_ev].astype(np.float32)
    S = noise_spectrum()                            # absolute noise power per bin
    fft = lambda x: tf.concat([tf.signal.fft(x[i:i + 2000]) for i in range(0, len(x), 2000)], 0)
    U_ev, U_bank = fft(d["ev_templates"][:n_ev]), fft(d["bank_templates"])
    sky_ev, sky = tf.constant(d["ev_sky"][:n_ev], tf.float32), tf.constant(d["sky"], tf.float32)
    iota, phic, psi, mt, snr = p[:, 2], p[:, 3], p[:, 4], p[:, 8], p[:, 9]
    cosi, A, B = np.cos(iota), 2 * phic + 2 * psi, 2 * phic - 2 * psi

    off_ev, off_bank = (tf.constant(d[k][:m], tf.float64) for k, m in (("ev_phase", n_ev), ("bank_phase", None)))
    pos = cosi >= 0

    # Control 1: labels against the stored noise-free strain.
    F = d["ev_sky"][:n_ev, :, 0] - 1j * d["ev_sky"][:n_ev, :, 1]
    rot = np.exp(2j * psi)[:, None]
    C = ((1 + cosi) ** 2 / 4)[:, None] * F * rot + ((1 - cosi) ** 2 / 4)[:, None] * np.conj(F * rot)
    e1, frac, shift = [], [], []
    for e in range(n_ev):
        z = matched_filter(tf.signal.fft(tf.cast(clean[e], tf.complex64)), U_ev[e:e + 1]).numpy()[:, 0]
        lag = np.round((mt[e] - T_REF + d["ev_sky"][e, :, 2]) * FS).astype(int) + HALF
        # the generator cuts the strain on the sample grid, so labels are good to one sample (UP steps)
        cand = [np.sum(np.conj(C[e]) * z[[0, 1], np.clip(lag + j, 0, 2 * HALF)]) for j in range(-UP, UP + 1)]
        j = int(np.argmax(np.abs(cand)))
        kk = cand[j]
        shift.append(j - UP)
        e1.append(abs(np.angle(kk * np.exp(-2j * phic[e]))))
        frac.append(abs(kk) / np.sqrt(np.sum(np.abs(C[e]) ** 2) * np.sum(clean[e] ** 2)))
    c1 = (np.median(e1), np.percentile(e1, 95), np.median(frac))
    ok1 = c1[0] < 0.05
    a0 = np.median(np.sqrt(np.sum(clean ** 2, (1, 2))) / snr)
    assert abs(a0 / A0 - 1) < 0.005, a0
    print(f"control 1 (labels vs clean strain): median |2φc error| {c1[0]:.4f} rad, 95% {c1[1]:.4f}, "
          f"overlap {c1[2]:.4f}, common time shift {np.min(shift)}..{np.max(shift)} of ±{UP} steps "
          f"(median {np.median(shift):.0f}, 1 step = 1/{FS} s): {'PASS' if ok1 else 'FAIL'}")

    # Control 2: SNR 40, masses and sky known.
    loud = clean * (40 / snr)[:, None, None].astype(np.float32) + (strain - clean)
    s40 = summarise(run_case(loud, U_ev, U_bank, off_ev, off_bank, sky_ev, sky, CASES[0], (35.0, 45.0), n, S), cosi, A, B)
    ok2 = s40["face"] < 0.15
    print(f"control 2 (SNR 40, mass+sky known): face-on error {s40['face']:.4f} rad, all {s40['mae']:.4f}, "
          f"calib z {s40['calib_z']:+.2f}, ESS {s40['ess']}: {'PASS' if ok2 else 'FAIL'}")

    out, arrays = {}, {"cosi": cosi, "snr": snr}
    for case in CASES:
        t0 = time.time()
        r = run_case(strain, U_ev, U_bank, off_ev, off_bank, sky_ev, sky, case, (7.0, 15.0), n, S)
        s = out[case] = summarise(r, cosi, A, B)
        phm = d["ev_phase"][:n_ev]
        s["targets"] = {
            "20 Hz combo": score(s["est"], s["true"], np.abs(r["EA"]) + np.abs(r["EB"])),
            "merger combo": score(np.where(pos, np.angle(r["MA"]), np.angle(r["MB"])), np.where(pos, A, B) + phm,
                                  np.abs(r["MA"]) + np.abs(r["MB"])),
            "H1 phase": score(np.angle(r["H"]), 2 * phic + phm + np.angle(C[:, 0]), np.abs(r["H"])),
        }
        for name, v in s["targets"].items():
            print(f"    {case} | {name:<12s} MAE {v['mae']:.4f} ± {v['se']:.4f}  cosΔ {v['cos']:.4f} (predicted {v['pred']:.4f}, z {v['z']:+.2f})")
        hi = snr > np.quantile(snr, 2 / 3)
        s["hi"] = np.abs((s["est"] - s["true"] + np.pi) % TWO_PI - np.pi)[hi].mean()
        arrays.update({f"{case}|{k}": v for k, v in {**r, "est": s["est"], "true": s["true"]}.items()})
        print(f"{case:<16s} MAE {s['mae']:.4f} ± {s['mae_se']:.4f}  cosΔ {s['cos']:+.4f} (predicted {s['pred_cos']:.4f}, "
              f"z {s['calib_z']:+.2f})  z_perm {s['perm']['z']:+.2f} p {s['perm']['p']:.4f}  face {s['face']:.3f} "
              f"edge {s['edge']:.3f} loud {s['hi']:.3f}  sign acc {s['sign_acc']:.3f}  ESS 5/50% {s['ess'].round()}  "
              f"halves {s['halves']:.3f}  tail {s['tail']:.1e}  [{time.time() - t0:.0f} s]")
    np.savez_compressed(OUT_DIR / f"ceiling_events_{ts}.npz", **arrays)

    ok3 = all(abs(v["z"]) < 3 for s in out.values() for v in s["targets"].values())
    print(f"control 3 (calibration, all cases): {'PASS' if ok3 else 'FAIL'}")
    md = OUT_DIR / f"ceiling_{ts}.md"
    with open(md, "w") as f:
        f.write("# Recoverability ceiling for the observable combination\n\n")
        f.write(f"**Generated**: {stamp}\n**Script**: `ceiling_posterior.py` (auto-generated report, do not hand-edit).\n")
        f.write(f"**Setup**: first {n_ev} validation events, dataset strain and priors, {n} importance samples per event, "
                f"{len(d['bank_templates'])} templates for unknown masses, seed {SEED}. Chance MAE = π/2 ≈ 1.5708 rad.\n\n")
        f.write("## Controls\n\n")
        f.write(f"- Labels against noise-free strain: median 2φc error {c1[0]:.4f} rad (95%: {c1[1]:.4f}), overlap {c1[2]:.4f}: **{'PASS' if ok1 else 'FAIL'}**.\n")
        f.write(f"- SNR 40, masses and sky known: face-on mean error {s40['face']:.4f} rad (all events {s40['mae']:.4f}): **{'PASS' if ok2 else 'FAIL'}**.\n")
        f.write(f"- Calibration, achieved against predicted mean cos Δ, abs z < 3 in every case: **{'PASS' if ok3 else 'FAIL'}**.\n\n")
        f.write("## Best achievable error (rad), SNR 7–15\n\n")
        f.write("| Estimator is told | MAE | ± s.e. | margin over chance | mean cos Δ | predicted cos Δ | calib z | perm z | perm p |\n|---|---|---|---|---|---|---|---|---|\n")
        for c, s in out.items():
            f.write(f"| {c} | {s['mae']:.4f} | {s['mae_se']:.4f} | {np.pi / 2 - s['mae']:+.4f} | {s['cos']:+.4f} | {s['pred_cos']:.4f} | "
                    f"{s['calib_z']:+.2f} | {s['perm']['z']:+.2f} | {s['perm']['p']:.4f} |\n")
        f.write("\n## All three targets\n\n| Estimator is told | Target | MAE | ± s.e. | mean cos Δ | predicted | calib z |\n|---|---|---|---|---|---|---|\n")
        for c, s in out.items():
            for name, v in s["targets"].items():
                f.write(f"| {c} | {name} | {v['mae']:.4f} | {v['se']:.4f} | {v['cos']:+.4f} | {v['pred']:.4f} | {v['z']:+.2f} |\n")
        f.write("\n## Subsets and sampler health\n\n")
        f.write("| Estimator is told | face-on (abs cos ι > 0.9) | edge-on (abs cos ι ≤ 0.5) | loudest SNR third | sign(cos ι) accuracy | ESS 5% / median | halves agreement (mean cos) | weight in lower-ranked half of templates |\n|---|---|---|---|---|---|---|---|\n")
        for c, s in out.items():
            f.write(f"| {c} | {s['face']:.4f} (n={s['n_face']}) | {s['edge']:.4f} (n={s['n_edge']}) | {s['hi']:.4f} | {s['sign_acc']:.3f} | "
                    f"{s['ess'][0]:.0f} / {s['ess'][1]:.0f} | {s['halves']:.3f} | {s['tail']:.1e} |\n")
        f.write(f"\nPer-event results: `ceiling_events_{ts}.npz`.\n")
        if not (ok1 and ok2 and ok3):
            f.write("\n**A control failed: the numbers above are untrusted.**\n")
    print(f"Report: {md}")


if __name__ == "__main__":
    main()
