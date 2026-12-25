#!/usr/bin/env python
"""How much of each fresh-noise run's error is explained by two fixed answers?

The estimates of a run are split into two groups on the circle (two-means), and every estimate is replaced by the
mean direction of its group.  A run that tracks its target loses much accuracy; a run that only sorts events into
two halves loses almost none.  Control: H x cnn_attention, recovered in all seeds, must lose at least 0.1 rad.

    python experiments/phic_psi_poc-redo/two_answer_check.py        (CPU)

Output: two_answer_output/two_answer_<ts>.{log,md}
"""

import sys

import numpy as np

from posthoc_common import HERE, start

sys.path.insert(0, str(HERE / "scripts"))
from make_tables import RETRAIN_FRESH_CSV  # noqa: E402

PRED = RETRAIN_FRESH_CSV.with_name(RETRAIN_FRESH_CSV.name.replace("retrain_eval_", "retrain_predictions_").replace(".csv", ".npz"))
OUT = HERE / "two_answer_output"


def err(a, b):
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def two_means(e):
    """Best of 12 starts by summed cosine distance; returns the group mean per event and the two means."""
    u, best = np.exp(1j * e), None
    for s in np.linspace(0, np.pi, 12, endpoint=False):
        c = np.exp(1j * np.array([s, s + np.pi]))
        for _ in range(100):
            g = np.argmax((u[:, None] * c.conj()).real, 1)
            c = np.array([np.exp(1j * np.angle(u[g == k].mean())) if (g == k).any() else c[k] for k in (0, 1)])
        score = (u * c[g].conj()).real.sum()
        if best is None or score > best[0]:
            best = (score, np.angle(c[g]), np.sort(np.angle(c) % (2 * np.pi)))
    return best[1:]


def main():
    ts, stamp = start(OUT, "two_answer")
    z, lines, loss = np.load(PRED), [], {}
    for arm in "HMR":
        for trunk in ("cnn_attention", "tcn"):
            for seed in (101, 202, 303):
                n = f"{arm}_{trunk}_s{seed}_fresh"
                t, e = z[f"{n}|true"], z[f"{n}|est"]
                rep, c = two_means(e)
                full, two = err(e, t).mean(), err(rep, t).mean()
                top = np.histogram(e % (2 * np.pi), 72, (0, 2 * np.pi))[0].max() / len(e)
                loss[n] = two - full
                lines.append(f"| {arm} | {trunk} | {seed} | {full:.4f} | {two:.4f} | {two - full:+.4f} | {c[0]:.2f}, {c[1]:.2f} | {100 * top:.1f}% |")
    ok = all(loss[f"H_cnn_attention_s{s}_fresh"] >= 0.1 for s in (101, 202, 303))
    text = (f"# Two-answer check of the fresh-noise runs\n\n**Generated**: {stamp}\n**Script**: `two_answer_check.py` (auto-generated report, do not hand-edit).\n"
            f"**Source**: `{PRED.name}`, all 5,000 validation events.\n\nControl (H x cnn_attention loses at least 0.1 rad in every seed): **{'PASS' if ok else 'FAIL'}**.\n\n"
            "| Arm | Trunk | Seed | MAE | MAE with two answers | Difference | The two answers (rad) | Events in the fullest 5° bin |\n|---|---|---|---|---|---|---|---|\n"
            + "\n".join(lines) + "\n")
    print(text)
    (OUT / f"two_answer_{ts}.md").write_text(text)


if __name__ == "__main__":
    main()
