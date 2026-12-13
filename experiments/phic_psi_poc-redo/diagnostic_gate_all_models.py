#!/usr/bin/env python
"""Post hoc: the Step 0 std_ratio gate applied to all four analysed Round-1 runs.

`preregistration_lam_retune.md` applies the gate to `poc_redo_b` (primary) and
`poc_redo_a` (control) only. This script applies the same function and
thresholds (imported from `diagnostic_logvar_gate.py`, not re-implemented) to
those two runs and also to `tcn` and `cnn_attention`, which the
pre-registration does not cover. The result for the latter two is post hoc and
certifies nothing; it exists so that any statement about which models pass the
numeric criterion can be traced to a file.

Two controls must read correctly before any verdict is trusted:

1. Positive control: the `mchirp` head passes the gate in every run.
2. Reproduction: the `poc_redo_a`/`poc_redo_b` readings match
   `diagnostic_output/diagnostic_logvar_gate_20260915_101447.md`.

Usage (safe to run locally, CPU-only, reads history.csv only)::

    python experiments/phic_psi_poc-redo/diagnostic_gate_all_models.py
"""

from __future__ import annotations

import sys
from datetime import datetime as _dt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_EXPERIMENT_DIR))

from diagnostic_logvar_gate import (  # noqa: E402
    GATE_WINDOW,
    HEADS,
    OUT_DIR,
    STD_RATIO_FRAC_THRESHOLD,
    STD_RATIO_HIGH,
    STD_RATIO_LOW,
    STD_RATIO_TREND_THRESHOLD,
    _Tee,
    std_ratio_gate,
)

from experiments.plot_style import update_style  # noqa: E402

# Round-1 (lambda = 0.01) runs, pinned by timestamp: (run directory, covered by
# the pre-registration).
RUNS = {
    "poc_a": ("phic_psi_poc_redo_a/20260915_051948", True),
    "poc_b": ("phic_psi_poc_redo_b/20260915_061008", True),
    "tcn": ("phic_psi_redo_tcn/20260915_064106", False),
    "cnn_attention": ("phic_psi_redo_cnn_attention/20260915_054256", False),
}
CONTROL_HEAD = "mchirp"

# (frac_unhealthy, trend, final) as printed in
# diagnostic_logvar_gate_20260915_101447.md.
REFERENCE = {
    ("poc_b", "coa_phase"): (0.225, 0.00638, 0.583),
    ("poc_b", "polarization_angle"): (0.850, -0.00402, 0.251),
    ("poc_a", "coa_phase"): (0.750, -0.00721, 0.407),
    ("poc_a", "polarization_angle"): (1.000, 0.00076, 0.374),
}


def _full_trajectory(history_csv: Path, head: str) -> dict:
    """Statistics over every epoch, not only the gate window."""
    s = pd.read_csv(history_csv)[f"val_std_ratio_{head}"]
    outside = (s < STD_RATIO_LOW) | (s > STD_RATIO_HIGH)
    return {
        "n_epochs": int(len(s)),
        "min": float(s.min()),
        "max": float(s.max()),
        "n_outside": int(outside.sum()),
        # 1-based epoch number of the last reading outside the band.
        "last_outside": int(outside[outside].index.max()) + 1 if outside.any() else None,
    }


def _matches_reference(result: dict, ref: tuple[float, float, float]) -> bool:
    frac, trend, final = ref
    return (
        abs(result["frac_unhealthy"] - frac) <= 5e-4
        and abs(result["trend"] - trend) <= 5e-6
        and abs(result["final_value"] - final) <= 5e-4
    )


def _plot(histories: dict[str, Path], stem: str) -> None:
    update_style()
    fig, axes = plt.subplots(1, len(histories), figsize=(4.5 * len(histories), 3.8),
                             sharey=True, squeeze=False)
    for ax, (model, path) in zip(axes[0], histories.items()):
        df = pd.read_csv(path)
        for head in (*HEADS, CONTROL_HEAD):
            ax.plot(df["epoch"] + 1, df[f"val_std_ratio_{head}"], label=head)
        ax.axhspan(STD_RATIO_LOW, STD_RATIO_HIGH, color="green", alpha=0.08, label="healthy band")
        ax.axvline(len(df) - GATE_WINDOW + 1, color="gray", linestyle="--", alpha=0.6)
        covered = "pre-registered" if RUNS[model][1] else "post hoc"
        ax.set_title(f"{model} ({covered})".replace("_", " "))
        ax.set_xlabel("epoch")
    axes[0][0].set_ylabel("std ratio (validation)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, [l.replace("_", " ") for l in labels], loc="lower center", ncol=len(labels))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=200 if ext == "png" else None)
    plt.close(fig)


def main() -> int:
    stem = f"diagnostic_gate_all_models_{_dt.now().strftime('%Y%m%d_%H%M%S')}"
    tee = _Tee(str(OUT_DIR / f"{stem}.log"))
    sys.stdout = tee

    histories = {m: _REPO_ROOT / "runs" / d / "history.csv" for m, (d, _) in RUNS.items()}
    rows, controls, mismatches = [], [], []
    for model, path in histories.items():
        control = std_ratio_gate(path, CONTROL_HEAD)
        controls.append((model, control))
        for head in HEADS:
            result = std_ratio_gate(path, head)
            if "frac_unhealthy" not in result:
                raise SystemExit(f"{model}/{head}: {result['reason']}")
            if (model, head) in REFERENCE and not _matches_reference(result, REFERENCE[(model, head)]):
                mismatches.append(f"{model}/{head}")
            rows.append((model, head, RUNS[model][1], result, _full_trajectory(path, head)))

    control_ok = all(c.get("passed", False) for _, c in controls)
    trusted = control_ok and not mismatches

    md = [
        "# Step 0 std_ratio gate applied to all four analysed Round-1 runs",
        "",
        f"**Generated**: {_dt.now().astimezone().isoformat(timespec='minutes')}",
        "**Script**: `diagnostic_gate_all_models.py` (auto-generated report, do not hand-edit).",
        "",
        "The pre-registration covers `poc_a` and `poc_b` only.",
        "The readings for `tcn` and `cnn_attention` are post hoc and certify nothing.",
        f"Criterion: fewer than {STD_RATIO_FRAC_THRESHOLD:.0%} of the last {GATE_WINDOW} epochs outside "
        f"[{STD_RATIO_LOW}, {STD_RATIO_HIGH}], and |trend| < {STD_RATIO_TREND_THRESHOLD} per epoch.",
        "",
        "## Controls",
        "",
        f"Positive control (`{CONTROL_HEAD}` passes in every run): **{'PASS' if control_ok else 'FAIL'}**.",
        "Reproduction of `diagnostic_logvar_gate_20260915_101447.md` for `poc_a`/`poc_b`: "
        + ("**PASS**." if not mismatches else f"**FAIL** ({', '.join(mismatches)})."),
        "",
        "| Model | frac. unhealthy | trend/ep | final | Gate |",
        "|---|---|---|---|---|",
    ]
    for model, c in controls:
        md.append(f"| {model} | {c['frac_unhealthy']:.3f} | {c['trend']:+.5f} | "
                  f"{c['final_value']:.3f} | {'PASS' if c['passed'] else 'FAIL'} |")
    md += [
        "",
        "## Gate readings" + ("" if trusted else " (UNTRUSTED: a control failed)"),
        "",
        "| Model | Head | Covered | frac. unhealthy (gate window) | trend/ep | final | Gate | "
        "min / max (all epochs) | epochs outside band | last epoch outside |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model, head, covered, r, t in rows:
        md.append(
            f"| {model} | {head} | {'yes' if covered else 'no (post hoc)'} | {r['frac_unhealthy']:.3f} | "
            f"{r['trend']:+.5f} | {r['final_value']:.3f} | {'PASS' if r['passed'] else 'FAIL'} | "
            f"{t['min']:.3f} / {t['max']:.3f} | {t['n_outside']} of {t['n_epochs']} | "
            f"{t['last_outside'] if t['last_outside'] is not None else 'none'} |"
        )
    md += ["", "## Per model (both heads must pass)", ""]
    for model, (_, covered) in RUNS.items():
        passed = all(r["passed"] for m, _, _, r, _ in rows if m == model)
        md.append(f"- `{model}` ({'pre-registered' if covered else 'post hoc'}): "
                  f"**{'PASS' if passed else 'FAIL'}**.")
    md += ["", "## Runs", ""]
    md += [f"- `{m}`: `runs/{d}/history.csv`" for m, (d, _) in RUNS.items()]

    text = "\n".join(md) + "\n"
    (OUT_DIR / f"{stem}.md").write_text(text)
    print(text)
    _plot(histories, stem)
    print(f"Wrote {OUT_DIR / stem}.{{log,md,png,pdf}}")

    sys.stdout = tee.stdout
    tee.close()
    return 0 if trusted else 1


if __name__ == "__main__":
    sys.exit(main())
