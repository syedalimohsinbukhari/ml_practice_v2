#!/usr/bin/env python
"""Trace every measured number in the paper's prose to a result file.

The script pulls every decimal, percentage and thousands-separated number out of the paper's
section files (comments, labels, citations and the generated tables excluded; those tables are
checked by ``sync_paper_assets.py --check``).  Each number must be listed in ``CLAIMS`` for that
section with either

* a source file and the text it must contain there, or
* ``DEF``: a setting, definition or arithmetic result with no result file, with the reason.

It fails on an unlisted number, on a source that no longer contains its text, and on a listed
number that the paper no longer uses.  Control: a corrupted copy of one number must be caught.

    python experiments/phic_psi_poc-redo/scripts/trace_paper_numbers.py            # the paper
    python experiments/phic_psi_poc-redo/scripts/trace_paper_numbers.py --chapter  # the thesis chapter

The chapter shares the paper's text, so its sections use the same map plus ``CHAPTER_EXTRA``.

Output: paper_trace_output/{paper,chapter}_trace_<timestamp>.{log,md}; exit code 1 on any failure.
"""

from __future__ import annotations

import datetime
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PAPER = HERE.parents[2] / "gw_research_paper"
OUT_DIR = HERE / "paper_trace_output"
DEF = None

CEIL = "ceiling_output/ceiling_20261224_214506.md"
SWEEP = "combo_sweep_output/combo_sweep_20261224_211742.md"
PYCBC = "pycbc_combo_check_output/pycbc_combo_check_20261223_150143.md"
COMBO = "combo_bootstrap_output/combo_bootstrap_20261224_165242.md"
COSI = "inclination_output/inclination_cos_20261224_165336.md"
BOOT = "bootstrap_output/bootstrap_ang_mae_20260916_113955.md"
SNR = "snr_output/snr_stratification_20260916_113730.md"
SKY = "snr_output/snr_stratification_sky_position_20260918_153412.md"
ANA = "analysis_output/analysis_report_20261019_125442.md"
DIAG = "diagnostic_output/diagnostic_checks_20260916_113913.log"
GATE = "diagnostic_output/diagnostic_logvar_gate_20260916_085902.md"
GATE4 = "diagnostic_output/diagnostic_gate_all_models_20261130_104835.md"
PERT = "perturbation_trace_output/perturbation_trace_early_20260916_114129.md"
EVAL = "retrain_output/retrain_eval_20261225_032314.md"
FINAL = "retrain_output/retrain_eval_final_20261225_032752.md"
TRAJ = "retrain_output/retrain_eval_trajectories_20261225_032735.md"
FRESH = "retrain_output/retrain_eval_fresh_final_20261225_223130.md"
FTRAJ = "retrain_output/retrain_eval_fresh_trajectories_20261225_223606.md"
SCREEN = "tables_output/generated/tab_screen.tex"
LABELS = "diagnostic_output/true_label_stats.csv"
COLL = "collapse_output/collapse_20261225_195128.md"
TWO = "two_answer_output/two_answer_20261226_010643.md"
AUDIT = "audit_items_output/audit_items_20261225_182908.md"

CHANCE = (DEF, "π/2, chance for period 2π")
FLOOR = (DEF, "registered effect-size floor")
LAMBDA = (DEF, "penalty weight, a setting")
C890 = (CEIL, "| nothing known | 0.8901 | 0.0227 |")
H_FIXED = (CEIL, "| nothing known | H1 phase | 0.6026 |")
M_CEIL = (CEIL, "| nothing known | merger combo | 0.7997 |")
H1, H2, H3 = [(FRESH, f"| H | cnn_attention | {s} | {v} |") for s, v in ((101, "0.9723"), (202, "1.0002"), (303, "0.9842"))]

CLAIMS: dict[str, dict[str, tuple[str | None, str]]] = {
    "000_abstract": {"0.890": C890, "0.023": C890, "1.571": CHANCE, "0.97": H1, "1.00": H2, "0.603": H_FIXED},
    "001_introduction": {"0.890": C890, "1.571": CHANCE},
    "002_problem-formulation": {"0.5": (DEF, "gate band"), "2.0": (DEF, "gate band")},
    "003_prereq_study": {
        "2.4": (SWEEP, "max difference 2.37e-05"), "2.8": (SWEEP, "2.76e-07"), "1.8": (SWEEP, "1.80e+00"),
        "1,000": (CEIL, "first 1000 validation events"), "0.890": C890, "0.023": C890, "1.571": CHANCE,
        "0.538": (CEIL, "| mass known | 0.5379 | 0.0193 |"), "0.019": (CEIL, "| mass known | 0.5379 | 0.0193 |"),
        "0.165": (CEIL, "| mass+sky known | 0.1653 | 0.0049 |"), "0.005": (CEIL, "| mass+sky known | 0.1653 | 0.0049 |")},
    "004_methods": {
        "0.20": (DEF, "dataset file, min q 0.2027"), "1.00": (DEF, "dataset file, max q 0.99998"),
        "8.84": (DEF, "dataset file, min chirp mass 8.840"), "43.45": (DEF, "dataset file, max chirp mass 43.451"),
        "0.99": (SCREEN, "0.994"), "1.02": (SCREEN, "1.018"), "0.01": LAMBDA, "0.05": LAMBDA, "0.10": LAMBDA,
        "0.5": (DEF, "plateau factor"), "10,000": (BOOT, "**N bootstrap**: 10000"), "6%": (DEF, "0.10/(π/2) = 6.4 %"),
        "13%": (DEF, "0.10/(π/4) = 12.7 %")},
    "005_diagnostics": {
        "0.01": LAMBDA, "0.013": (LABELS, "0.0128"), "0.4245": (DIAG, "0.42454284"), "0.375": (DIAG, "0.37522462"),
        "0.570": (DIAG, "0.57028604"), "0.514": (DIAG, "0.51384407"), "0.728": (DIAG, "0.72795123"),
        "0.921": (ANA, "| 0.9214 |"), "0.961": (ANA, "| 0.9609 |"), "0.901": (ANA, "| 0.9014 |"),
        "0.749": (ANA, "| 0.7489 |"), "0.794": (ANA, "| 0.7939 |"), "77.5": (ANA, "77.5°"), "87.1": (ANA, "87.1°")},
    "006_results": {
        "0.9999": ("NOTES.md", "combo_A=0.9999, combo_B=0.9895"), "0.9895": ("NOTES.md", "combo_A=0.9999, combo_B=0.9895"),
        "0.01": LAMBDA, "0.9": (DEF, "collapse grade rule"), "0.5": (DEF, "collapse grade rule"),
        "99.9%": ("NOTES.md", "top bin is 0.999"), "5,000": (DEF, "validation split size"),
        "1.45": (DIAG, "angle=-1.4534"), "2.22": (DIAG, "angle=-2.2193"), "1.76": (DIAG, "angle=1.7642"),
        "1.468": (DIAG, "angle=1.4682"), "1.496": (DIAG, "angle=1.4964"), "1.499": (DIAG, "angle=1.4988"),
        "1.552": (COMBO, "| tcn | observable | 1.5518 |"), "1.585": (COMBO, "| poc_a | observable | 1.5854 |"),
        "0.0138": (COMBO, "| 0.0138 |"), "0.905": (COMBO, "| 0.9053 |"), "0.05": (DEF, "α"),
        "0.0125": (DEF, "0.05/4"), "0.00417": (DEF, "0.05/12"), "0.0003": (BOOT, "p=0.0003"),
        "0.0223": (BOOT, "p=0.0223"), "0.0052": (BOOT, "p=0.0052"), "0.0059": (BOOT, "p=0.0059"), "0.10": FLOOR,
        "0.021": (SNR, "+0.0209"), "0.75": (DIAG, "norm=0.7464"), "0.83": (DIAG, "norm=0.8288"),
        "0.25": (COSI, "| 0.2560 |"), "0.56": (PERT, "| -0.56 |"), "0.94": (PERT, "| +0.94 |"),
        "0.32": (COSI, "| 0.317 |"), "0.60": (COSI, "| 0.603 |"), "0.040": (COSI, "| +0.040 |"),
        "0.060": (COSI, "| +0.060 |"), "0.0042": (COSI, "| 0.0042 |"), "77.5": (ANA, "77.5°"), "87.1": (ANA, "87.1°"),
        "89.4": (SKY, "~89.4°"), "80.15": (SKY, "| 80.15 |"), "77.95": (SKY, "| 77.95 |"), "74.47": (SKY, "| 74.47 |")},
    "007_pre-registered-lambda-retune": {
        "0.10": LAMBDA, "0.05": LAMBDA, "0.01": LAMBDA, "299.6": (COLL, "299.6°"), "0.16": (COLL, "| 0.16° |"), "0.964": (COLL, "| 0.964 |"), "0.929": (COLL, "| 0.929 |"),
        "0.930": (GATE, "| 0.930 | PASS |"), "0.683": (GATE4, "| 0.683 | PASS |"), "0.758": (GATE4, "| 0.758 | PASS |")},
    "0075_corrected_retrain": {
        "0.05": (DEF, "α before correction"), "0.10": FLOOR, "0.129": (EVAL, "| 0.1294 |"), "1.00": (EVAL, "| 1.00 |"),
        "0.157": (EVAL, "| H | cnn_attention | 101 | 0.1570 |"), "0.096": (EVAL, "| H | tcn | 101 | 0.0958 |"),
        "1.099": (EVAL, "| M | tcn | 101 | 1.0985 |"), "0.17": (EVAL, "0.172 / 0.812"), "0.62": (EVAL, "0.619 / 1.001"),
        "0.81": (TRAJ, "0.810 @ 46"), "1.02": (DEF, "largest validation loss in the 12 cnn_attention histories, 1.017"),
        "25,000": (DEF, "training split size"), "5,000": (DEF, "validation split size"), "1,000": (CEIL, "first 1000 validation events"), "0.972": H1, "1.000": H2, "0.984": H3,
        "59%": (FTRAJ, "+59.1%"), "1.385": (FRESH, "| H | tcn | 202 | 1.3852 |"), "1.406": (TWO, "| 1.4064 |"), "42.4%": (TWO, "| 42.4% |"),
        "0.21": (TWO, "+0.2136"), "0.68": (FRESH, "| 0.6829 |"), "1.523": (FRESH, "| M | cnn_attention | 202 | 1.5229 |"), "0.0002": (FRESH, "| 0.0002 |")},
    "008_discussion": {
        "1.572": (COLL, "| 1.572 rad"),
        "0.603": H_FIXED, "0.800": M_CEIL, "0.890": C890, "0.54": (DEF, "history.csv of the September cnn_attention run, 0.535"),
        "0.56": (DEF, "history.csv of the September cnn_attention run, 0.564"), "1.0": (SCREEN, "1.001"),
        "0.44": (DEF, "same histories, 0.438"), "0.47": (DEF, "same histories, 0.474"),
        "0.003": (DEF, "same histories, last ten epochs, 0.0026"), "0.05": (DEF, "same histories, 0.049"),
        "1.340": (FINAL, "| 1.3402 |"), "1.532": (FINAL, "| 1.5317 |"), "0.966": (ANA, "0.9656"), "0.629": (ANA, "0.6288"),
        "0.532": (ANA, "0.5315"), "0.836": (ANA, "0.8363"), "0.10": LAMBDA,
        "0.538": (CEIL, "| mass known | 0.5379 |"), "0.165": (CEIL, "| mass+sky known | 0.1653 |")},
    "009_conclusion": {"0.890": C890, "1.571": CHANCE},
    "010_appendix1": {"0.00417": (DEF, "0.05/12"), "0.05": (DEF, "α")},
}
CHAPTER = HERE / "thesis/chapter_phic_psi_degeneracy.tex"
PREREQ = "prereq_checks_output/prereq_checks_20260914_160834.log"
EDGE = "inclination_output/inclination_stratification_20260916_113601.md"
BANDS = "inclination_output/inclination_control_stratification_20260916_113639.md"
# Numbers that only the chapter uses, by the paper section they sit in.
CHAPTER_EXTRA: dict[str, dict[str, tuple[str | None, str]]] = {
    "003_prereq_study": {
        "1.65": ("sweep_1_1_ratio_vs_iota.csv", "combo_B,1.6454244588716385"),
        "0.142": ("curriculum_dip_output/curriculum_dip_20261101_115902.md", "| 0.363 | 0.142 |"),
        "28.7%": (PREREQ, "(|cos ι| > 0.9): 28.7%"), "32.7%": (PREREQ, "(|cos ι| < 0.5): 32.7%"),
        "0.9": (DEF, "face-on band edge"), "0.5": (DEF, "edge-on band edge")},
    "006_results": {"0.017": (BANDS, "| 0.0166 |"), "0.0457": (EDGE, "| -0.0457 |"), "0.0028": (EDGE, "| +0.0028 |")},
    "007_pre-registered-lambda-retune": {
        "0.700": (GATE4, "| tcn | coa_phase | no (post hoc) | 0.700 |"),
        "0.175": (GATE4, "| tcn | polarization_angle | no (post hoc) | 0.175 |")},
}
CHAPTER_SECTIONS = {
    "intro": "001_introduction", "problem": "002_problem-formulation", "prereq": "003_prereq_study", "methods": "004_methods",
    "arc": "005_diagnostics", "results": "006_results", "prereg": "007_pre-registered-lambda-retune",
    "retrain": "0075_corrected_retrain", "discussion": "008_discussion", "conclusion": "009_conclusion", "appendix": "010_appendix1",
}
NUMBER = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+|(?<![\w.])\d+\.\d+\s?%?|(?<![\w.])\d+\s?%")


def numbers(tex: str) -> set[str]:
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\(?:label|ref|citep?|input|includegraphics(?:\[[^]]*\])?|texttt|url|vspace|hspace)\{[^{}]*(?:\\_[^{}]*)*\}", "", tex)
    tex = re.sub(r"p\{[\d.]+\\textwidth\}", "", tex)   # column widths
    tex = tex.replace("{,}", ",").replace(r"\num{25000}", "").replace(r"\num{5000}", "").replace("\\%", "%")
    tex = re.sub(r"\\[a-zA-Z]+", " ", tex)  # so that a number right after a macro (\\pm0.023) is seen
    return {m.replace(" ", "") for m in NUMBER.findall(tex)}


def paper_sections() -> dict[str, str]:
    return {p.stem: p.read_text() for p in sorted(PAPER.glob("0*.tex")) if p.stem != "000_preamble"}


def chapter_sections() -> dict[str, str]:
    """The chapter's text by the name of the matching paper section; the summary is the abstract."""
    parts = re.split(r"\\section\*?\{.*\}\n\\label\{sec:phicpsi:(\w+)\}", CHAPTER.read_text())
    summary = parts[0].split(r"\label{ch:phicpsi}")[1]
    return {"000_abstract": summary} | {CHAPTER_SECTIONS[k]: v for k, v in zip(parts[1::2], parts[2::2])}


def check(name: str, tex: str) -> tuple[list[str], list[tuple[str, str, str]]]:
    found, claims = numbers(tex), CLAIMS[name]
    bad, rows = [f"{name}: {n} is in the text but not in the map" for n in sorted(found - claims.keys())], []
    bad += [f"{name}: {n} is in the map but not in the text" for n in sorted(claims.keys() - found)]
    for n in sorted(found & claims.keys()):
        src, text = claims[n]
        ok = src is DEF or text in (HERE / src).read_text()
        if not ok:
            bad.append(f"{name}: {n}: `{text}` not found in {src}")
        rows.append((n, src or "definition or derived", text))
    return bad, rows


def main() -> int:
    OUT_DIR.mkdir(exist_ok=True)
    now = datetime.datetime.now()
    chapter = "--chapter" in sys.argv[1:]
    kind, texts = ("chapter", chapter_sections()) if chapter else ("paper", paper_sections())
    if chapter:
        for name, extra in CHAPTER_EXTRA.items():
            CLAIMS[name] = CLAIMS[name] | extra
    lines = [f"# Number trace of the {kind}", "", f"**Generated**: {now:%Y-%m-%d %H:%M} +05:00",
             "**Script**: `scripts/trace_paper_numbers.py` (auto-generated report, do not hand-edit).", ""]
    bad, body, total = [], [], 0
    missing = texts.keys() ^ CLAIMS.keys()
    bad += [f"{m}: section and map disagree" for m in sorted(missing)]
    for name, tex in texts.items():
        if name in missing:
            continue
        b, rows = check(name, tex)
        bad, total = bad + b, total + len(rows)
        body += [f"\n## {name}\n", "| Number | Source | Text or reason |", "|---|---|---|"]
        body += [f"| {n} | `{s}` | {t.strip('| ').replace('|', '/')} |" for n, s, t in rows]
    abstract = texts["000_abstract"]
    control = bool(check("000_abstract", abstract.replace("0.890", "0.870"))[0])
    lines += [f"Control (a corrupted abstract number is caught): **{'PASS' if control else 'FAIL'}**.",
              f"Numbers traced: {total}; problems: {len(bad)}. Verdict: **{'PASS' if control and not bad else 'FAIL'}**."]
    lines += [f"- {b}" for b in bad] + body
    text = "\n".join(lines) + "\n"
    for ext in ("md", "log"):
        (OUT_DIR / f"{kind}_trace_{now:%Y%m%d_%H%M%S}.{ext}").write_text(text)
    print("\n".join(lines[5:7 + len(bad)]))
    return 0 if control and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
