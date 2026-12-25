#!/usr/bin/env python
"""Figures of the paper's retrain and gate sections, at print size (IEEE columns), from pinned result files.

* ``fig_results``   error of every run against guessing and the achievable error (two columns);
* ``fig_errors``    truth against estimate, and the error distribution against the posterior estimate (two columns);
* ``fig_first_campaign``  truth against estimate for the four runs of the first campaign (two columns);
* ``fig_curves``    training and validation loss with fixed and with fresh noise (one column);
* ``fig_tcn_control``  truth against estimate of the H1-phase control on the TCN, fresh noise (one column);
* ``fig_controls``  chirp-mass control of the first campaign (one column);
* ``fig_collapse``  the collapsed head that passes the numeric gate, next to a healthy head (one column).

    python experiments/phic_psi_poc-redo/paper_figures.py        (CPU)

Every plotted mean is recomputed from the stored predictions and must match the result table to 1e-3.
Output: paper_figures_output/fig_*.{pdf,png}, paper_figures_<ts>.{log,md}
"""

import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from posthoc_common import HERE, ROOT, start

sys.path.insert(0, str(HERE / "scripts"))
from make_tables import CEILING_MD, RETRAIN_CSV, RETRAIN_FRESH_CSV, md_rows  # noqa: E402  same pinned files as the table

OUT = HERE / "paper_figures_output"
EVENTS = HERE / "ceiling_output/ceiling_events_20261224_214506.npz"
PSI = HERE / "histogram_throwaway_output/predictions_polarization_angle.npz"
COMBO = HERE / "combo_bootstrap_output/combo_predictions_20261224_165242.npz"
SCALARS = HERE / "analysis_output/scalar_predictions_20261019_125442.npz"
R2_MC = {"poc_a": 0.9597, "poc_b": 0.9582, "tcn": 0.9609, "cnn_attention": 0.9214}      # analysis_report_20261019_125442.md
RUNS = {"poc_a": r"POC$_\mathrm{A}$", "poc_b": r"POC$_\mathrm{B}$", "tcn": "TCN", "cnn_attention": r"CNN$_\mathrm{attention}$"}
PSI_MAE = {"poc_a": 0.7850, "poc_b": 0.7837, "tcn": 0.7881, "cnn_attention": 0.7779}    # analysis_report_20261019_125442.md
COMBO_MAE = {"poc_a": 1.5854, "poc_b": 1.5602, "tcn": 1.5518, "cnn_attention": 1.5721}  # combo_bootstrap_20261224_165242.md
COLLAPSE = sorted((HERE / "collapse_output").glob("collapse_predictions_*.npz"))
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
CHANCE, TWO_PI = np.pi / 2, 2 * np.pi
NAME = {"H": "H1 phase\n(control)", "M": "Merger", "R": "20 Hz", "P": "20 Hz,\nbuilt"}
TRUNK = {"cnn_attention": r"CNN$_\mathrm{attention}$", "tcn": "TCN"}
CASE = {"H": "H1 phase", "M": "merger combo", "R": "20 Hz combo", "P": "20 Hz combo"}
SEEDS = ("101", "202", "303")


def style():
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": MUTED,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42, "legend.frameon": False,
        "grid.color": "#d9d9d9", "grid.linewidth": 0.4, "axes.axisbelow": True})


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", dpi=450)
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"figure: {stem}")


def rows(path):
    return [r for r in csv.DictReader(open(path)) if r["clean"] == "False"]


def preds(path):
    return np.load(path.with_name(path.name.replace("retrain_eval_", "retrain_predictions_").replace(".csv", ".npz")))


def wrap(x):
    return (x + np.pi) % TWO_PI - np.pi


def fig_results(fixed, fresh, ceiling):
    """One row per target; open circle: fixed noise; filled diamond: fresh noise; bar: achievable error."""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.25), sharex=True, sharey=True, layout="constrained")
    for ax, trunk in zip(axes, TRUNK):
        for i, arm in enumerate("HMRP"):
            ax.plot([ceiling[CASE[arm]]] * 2, [i - 0.34, i + 0.34], color=INK, lw=1.6, solid_capstyle="butt")
            for data, dy, kw in ((fixed, -0.16, dict(marker="o", mfc="white", mec=BLUE, mew=1.1, ms=4.8)),
                                 (fresh, 0.16, dict(marker="D", mfc=ORANGE, mec="white", mew=0.5, ms=5))):
                x = [float(r["mae"]) for r in data if (r["arm"], r["trunk"]) == (arm, trunk)]
                if x:
                    ax.plot(x, [i + dy] * len(x), ls="none", zorder=3, **kw)
        ax.axvline(CHANCE, color=MUTED, lw=0.9, ls="--", zorder=1)
        ax.set_title(TRUNK[trunk])
        ax.set_xlim(0.5, 1.68)
        ax.set_ylim(3.5, -0.5)
        ax.set_yticks(range(4), [NAME[a] for a in "HMRP"])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
        ax.set_xlabel("mean angular error (rad)")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles = [Line2D([], [], ls="none", marker="o", mfc="white", mec=BLUE, mew=1.1, ms=4.8, label="fixed noise, one run"),
               Line2D([], [], ls="none", marker="D", mfc=ORANGE, mec="white", mew=0.5, ms=5, label="fresh noise, one run"),
               Line2D([], [], color=INK, lw=1.6, label="achievable error"),
               Line2D([], [], color=MUTED, lw=0.9, ls="--", label="guessing")]
    fig.legend(handles=handles, loc="outside upper center", ncols=4, handletextpad=0.5)
    save(fig, "fig_results")


def pi_axis(ax, which, full=TWO_PI):
    """Ticks 0, half, full of a periodic axis."""
    lab = ["0", r"$\pi$", r"$2\pi$"] if full == TWO_PI else ["0", r"$\pi/2$", r"$\pi$"]
    getattr(ax, f"set_{which}lim")(0, full)
    getattr(ax, f"set_{which}ticks")([0, full / 2, full], lab)


def dots(ax, t, p, full=TWO_PI, c=BLUE):
    """Truth against estimate, every event; the angles are periodic, so opposite corners are neighbours."""
    ax.plot([0, full], [0, full], color=INK, lw=0.8, ls="--", zorder=3)
    ax.plot(t % full, p % full, ls="none", marker="o", ms=1.2, mew=0, color=c, alpha=0.5, rasterized=True)
    pi_axis(ax, "x", full)
    pi_axis(ax, "y", full)


def fig_errors(fresh, z, ev, checks, trunk="cnn_attention"):
    """Top: truth against estimate for the first seed; bottom: density of the error, three seeds pooled."""
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.3), sharey="row", layout="constrained")
    bins = np.linspace(-np.pi, np.pi, 37)
    pos = ev["cosi"] >= 0
    k = "nothing known|"
    est = {"R": wrap(ev[k + "est"] - ev[k + "true"])}
    # merger and H1 estimates are stored as posterior vectors; their truths come from the prediction files (same events)
    n = len(pos)
    est["M"] = wrap(np.where(pos, np.angle(ev[k + "MA"]), np.angle(ev[k + "MB"])) - z[f"M_{trunk}_s101_fresh|true"][:n])
    est["H"] = wrap(np.angle(ev[k + "H"]) - z[f"H_{trunk}_s101_fresh|true"][:n])
    title = {"H": "H1 phase (control)", "M": r"$2\varphi_c\pm2\psi$ at merger", "R": r"$2\varphi_c\pm2\psi$ at 20 Hz"}
    for (top, ax), arm in zip(axes.T, "HMR"):
        dots(top, z[f"{arm}_{trunk}_s101_fresh|true"], z[f"{arm}_{trunk}_s101_fresh|est"], c=ORANGE)
        top.set_title(title[arm])
        top.set_xlabel("truth (rad)")
        net = np.concatenate([wrap(z[f"{arm}_{trunk}_s{s}_fresh|est"] - z[f"{arm}_{trunk}_s{s}_fresh|true"]) for s in SEEDS])
        ax.axhline(1 / TWO_PI, color=MUTED, lw=0.9, ls="--", zorder=1)
        ax.hist(est[arm], bins, density=True, histtype="step", color=INK, lw=0.9)
        ax.hist(net, bins, density=True, histtype="stepfilled", color=ORANGE, alpha=0.35)
        ax.hist(net, bins, density=True, histtype="step", color=ORANGE, lw=1.4)
        ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
        ax.set_xlim(-np.pi, np.pi)
        ax.set_xlabel("estimate $-$ truth (rad)")
        for p in (top, ax):
            for s in ("top", "right"):
                p.spines[s].set_visible(False)
        table = np.mean([float(r["mae"]) for r in fresh if (r["arm"], r["trunk"]) == (arm, trunk)])
        checks.append((f"fig_errors, {arm}, network", np.abs(net).mean(), table))
        checks.append((f"fig_errors, {arm}, achievable", np.abs(est[arm]).mean(), CEIL[CASE[arm]]))
    axes[0, 0].set_ylabel("estimate (rad)")
    axes[1, 0].set_ylabel("density (rad$^{-1}$)")
    handles = [Line2D([], [], color=ORANGE, lw=1.4, label=f"{TRUNK[trunk]}, fresh noise"),
               Line2D([], [], color=INK, lw=0.9, label="posterior estimate (achievable)"),
               Line2D([], [], color=MUTED, lw=0.9, ls="--", label="guessing")]
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    save(fig, "fig_errors")


def fig_first_campaign(checks):
    """Truth against estimate for the four analysed runs: psi (top) and the scored combination (bottom)."""
    psi, combo = np.load(PSI), np.load(COMBO)
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.7), sharey="row", layout="constrained")
    for j, (m, name) in enumerate(RUNS.items()):
        dots(axes[0, j], psi[f"{m}__true"], psi[f"{m}__pred"], np.pi)
        pos = combo[f"{m}|cos_iota_true"] >= 0
        t, p = (np.where(pos, combo[f"{m}|combo_A_{q}"], combo[f"{m}|combo_B_{q}"]) for q in ("true", "pred"))
        dots(axes[1, j], t, p)
        axes[0, j].set_title(name)
        axes[0, j].set_xlabel(r"true $\psi$ (rad)")
        axes[1, j].set_xlabel(r"true $2\varphi_c\pm2\psi$ (rad)")
        d = psi[f"{m}__pred"] - psi[f"{m}__true"]
        checks.append((f"fig_first_campaign, psi, {m}", np.abs((d + np.pi / 2) % np.pi - np.pi / 2).mean(), PSI_MAE[m]))
        checks.append((f"fig_first_campaign, combination, {m}", np.abs(wrap(p - t)).mean(), COMBO_MAE[m]))
    axes[0, 0].set_ylabel(r"predicted $\psi$")
    axes[1, 0].set_ylabel(r"predicted $2\varphi_c\pm2\psi$")
    for ax in axes.flat:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    save(fig, "fig_first_campaign")


def fig_controls(checks):
    """Chirp mass, the scalar control, for the four runs of the first campaign."""
    z = np.load(SCALARS)
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.4), sharex=True, sharey=True, layout="constrained")
    for ax, (m, name) in zip(axes.flat, RUNS.items()):
        t, p = (next(z[k] for k in z.files if k.split(" ")[0].split("|")[0] == m and k.endswith(f"|mchirp|{q}")) for q in ("true", "pred"))
        ax.plot([8, 45], [8, 45], color=INK, lw=0.8, ls="--", zorder=3)
        ax.plot(t, p, ls="none", marker="o", ms=1.2, mew=0, color=BLUE, alpha=0.4, rasterized=True)
        r2 = 1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)
        ax.set(xlim=(8, 45), ylim=(8, 45), title=f"{name}, $R^2={r2:.3f}$")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        checks.append((f"fig_controls, R2, {m}", r2, R2_MC[m]))
    fig.supxlabel(r"true chirp mass ($M_\odot$)", fontsize=8)
    fig.supylabel(r"predicted chirp mass ($M_\odot$)", fontsize=8)
    save(fig, "fig_controls")


def fig_curves(fixed, fresh, trunk="cnn_attention"):
    """Rows: target; columns: noise; three seeds each."""
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.9), sharey=True, sharex="col", layout="constrained")
    for i, (arm, lab) in enumerate((("H", "H1 phase"), ("M", "Merger"))):
        for j, (data, noise) in enumerate(((fixed, "fixed noise"), (fresh, "fresh noise"))):
            ax = axes[i, j]
            ax.axhline(1, color=MUTED, lw=0.9, ls="--", zorder=1)
            for r in data:
                if (r["arm"], r["trunk"]) != (arm, trunk):
                    continue
                h = np.genfromtxt(ROOT / "runs" / r["run_dir"].split("/runs/")[1] / "history.csv", delimiter=",", names=True)
                tr, va = (np.mean([h[f"{p}circular_loss_{q}"] for q in ("coa_phase", "polarization_angle")], 0) for p in ("", "val_"))
                e = np.arange(1, len(tr) + 1)
                ax.plot(e, tr, color=ORANGE, lw=0.9)
                ax.plot(e, va, color=BLUE, lw=0.9)
            ax.set_title(f"{lab}, {noise}", pad=3)
            ax.set_xlim(1, len(tr))
            ax.set_ylim(0, 1.08)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    fig.supxlabel("epoch", fontsize=8)
    fig.supylabel("circular loss", fontsize=8)
    fig.legend(handles=[Line2D([], [], color=ORANGE, lw=1.2, label="training"), Line2D([], [], color=BLUE, lw=1.2, label="validation"),
                        Line2D([], [], color=MUTED, lw=0.9, ls="--", label="guessing")], loc="outside upper center", ncols=3)
    save(fig, "fig_curves")


def fig_tcn_control(fresh, z, checks):
    """Truth against estimate of the H1-phase control on the second network, one panel per seed."""
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.5), sharey=True, layout="constrained")
    for ax, s in zip(axes, SEEDS):
        n = f"H_tcn_s{s}_fresh"
        dots(ax, z[f"{n}|true"], z[f"{n}|est"], c=ORANGE)
        ax.set_box_aspect(1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        mae = float(next(r["mae"] for r in fresh if (r["arm"], r["trunk"], r["seed"]) == ("H", "tcn", s)))
        ax.set_title(f"{mae:.3f} rad")
        checks.append((f"fig_tcn_control, seed {s}", np.abs(wrap(z[f"{n}|est"] - z[f"{n}|true"])).mean(), mae))
    fig.supxlabel("true H1 phase (rad)", fontsize=8)
    axes[0].set_ylabel("estimate (rad)")
    save(fig, "fig_tcn_control")


def fig_collapse():
    z = np.load(COLLAPSE[-1])
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.85), layout="constrained")
    for ax, (t, p, title, lim) in zip(axes, ((z["mchirp_true"], z["mchirp_pred"], r"chirp mass ($M_\odot$)", (8, 45)),
                                            (z["phic_true"], z["phic_pred"], r"$\varphi_c$ (rad)", (0, TWO_PI)))):
        ax.plot(lim, lim, color=MUTED, lw=0.9, ls="--", zorder=1)
        ax.plot(t[:1500], p[:1500], ls="none", marker="o", ms=1.4, mew=0, color=BLUE, alpha=0.5, rasterized=True)
        ax.set(xlim=lim, ylim=lim, title=title, xlabel="true")
        ax.set_box_aspect(1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].set_xticks([0, np.pi, TWO_PI], ["0", r"$\pi$", r"$2\pi$"])
    axes[1].set_yticks([0, np.pi, TWO_PI], ["0", r"$\pi$", r"$2\pi$"])
    axes[0].set_ylabel("predicted")
    save(fig, "fig_collapse")


def main():
    global CEIL
    ts, stamp = start(OUT, "paper_figures")
    style()
    CEIL = {r[1]: float(r[2]) for r in md_rows(CEILING_MD) if r[0] == "nothing known" and len(r) == 7}
    fixed, fresh, checks = rows(RETRAIN_CSV), rows(RETRAIN_FRESH_CSV), []
    fig_results(fixed, fresh, CEIL)
    fig_errors(fresh, preds(RETRAIN_FRESH_CSV), np.load(EVENTS), checks)
    fig_curves(fixed, fresh)
    fig_tcn_control(fresh, preds(RETRAIN_FRESH_CSV), checks)
    fig_first_campaign(checks)
    fig_controls(checks)
    if COLLAPSE:
        fig_collapse()
    ok = all(abs(a - b) < 1e-3 for _, a, b in checks)
    lines = [f"| {n} | {a:.4f} | {b:.4f} |" for n, a, b in checks]
    text = (f"# Paper figures\n\n**Generated**: {stamp}\n**Script**: `paper_figures.py` (auto-generated report, do not hand-edit).\n"
            f"**Sources**: `{RETRAIN_CSV.name}`, `{RETRAIN_FRESH_CSV.name}`, `{EVENTS.name}`, `{CEILING_MD.name}`"
            f"{f', `{COLLAPSE[-1].name}`' if COLLAPSE else ''}.\n\nPlotted against tabulated mean error, agreement to 1e-3: **{'PASS' if ok else 'FAIL'}**.\n\n"
            "| Quantity | From the plotted data | From the result file |\n|---|---|---|\n" + "\n".join(lines) + "\n")
    print(text)
    (OUT / f"paper_figures_{ts}.md").write_text(text)


if __name__ == "__main__":
    main()
