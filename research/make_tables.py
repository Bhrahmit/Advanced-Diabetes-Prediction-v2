#!/usr/bin/env python3
"""
make_tables.py — Generate publication-ready tables and forest plots.

Reads from research/results/*.json and emits:
  - research/results/tables.md    (Markdown)
  - research/results/tables.tex   (LaTeX)
  - research/results/forest_auc.png
  - research/results/forest_f1.png

Extended to include mixed-availability and threshold-calibration experiments.
"""

import json
import sys
import warnings
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_json(name):
    """Load a JSON result file, or return None if missing."""
    path = RESULTS_DIR / name
    if not path.exists():
        print(f"[WARN] {path} not found — skipping")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_ci(mean, ci):
    """Format 'mean [lo, hi]'."""
    if ci and len(ci) == 2:
        return f"{mean:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"
    return f"{mean:.4f}"


def make_uq_table(uq_data):
    """Generate table from uq_eval.json."""
    if not uq_data:
        return "", ""

    strats = uq_data.get("strategies", {})
    rows_md = []
    rows_tex = []

    rows_md.append("## Table 1: Single-Split Evaluation with 95% Bootstrap CIs\n")
    rows_md.append(f"Test set size: {uq_data.get('test_size', '?')}, "
                   f"positive rate: {uq_data.get('positive_rate', '?')}, "
                   f"B={uq_data.get('B', '?')}\n")
    rows_md.append("| Strategy | AUC [95% CI] | F1 [95% CI] | Brier [95% CI] |")
    rows_md.append("|----------|-------------|-------------|----------------|")

    rows_tex.append(r"\begin{table}[ht]")
    rows_tex.append(r"\centering")
    rows_tex.append(r"\caption{Single-split evaluation with 95\% bootstrap CIs}")
    rows_tex.append(r"\begin{tabular}{lccc}")
    rows_tex.append(r"\toprule")
    rows_tex.append(r"Strategy & AUC [95\% CI] & F1 [95\% CI] & Brier [95\% CI] \\")
    rows_tex.append(r"\midrule")

    for name, vals in strats.items():
        auc_str = format_ci(vals["auc"], vals.get("auc_ci"))
        f1_str = format_ci(vals["f1"], vals.get("f1_ci"))
        brier_str = format_ci(vals["brier"], vals.get("brier_ci"))

        rows_md.append(f"| {name} | {auc_str} | {f1_str} | {brier_str} |")
        rows_tex.append(f"{name} & {auc_str} & {f1_str} & {brier_str} \\\\")

    rows_tex.append(r"\bottomrule")
    rows_tex.append(r"\end{tabular}")
    rows_tex.append(r"\end{table}")

    return "\n".join(rows_md), "\n".join(rows_tex)


def make_multiseed_table(ms_data):
    """Generate table from multiseed.json."""
    if not ms_data:
        return "", ""

    summary = ms_data.get("summary", {})
    rows_md = []
    rows_tex = []

    rows_md.append("\n## Table 2: 10-Seed Repeated Hold-Out (Mean ± SD)\n")
    rows_md.append("| Strategy | AUC | F1 | Brier |")
    rows_md.append("|----------|-----|----|----- |")

    rows_tex.append(r"\begin{table}[ht]")
    rows_tex.append(r"\centering")
    rows_tex.append(r"\caption{10-seed repeated hold-out (mean $\pm$ SD)}")
    rows_tex.append(r"\begin{tabular}{lccc}")
    rows_tex.append(r"\toprule")
    rows_tex.append(r"Strategy & AUC & F1 & Brier \\")
    rows_tex.append(r"\midrule")

    for name, vals in summary.items():
        auc = f"{vals['auc_mean']:.4f}±{vals['auc_std']:.4f}"
        f1 = f"{vals['f1_mean']:.4f}±{vals['f1_std']:.4f}"
        brier = f"{vals['brier_mean']:.4f}±{vals['brier_std']:.4f}"

        rows_md.append(f"| {name} | {auc} | {f1} | {brier} |")
        rows_tex.append(f"{name} & {auc} & {f1} & {brier} \\\\")

    rows_tex.append(r"\bottomrule")
    rows_tex.append(r"\end{tabular}")
    rows_tex.append(r"\end{table}")

    return "\n".join(rows_md), "\n".join(rows_tex)


def make_mixed_avail_table(ma_data):
    """Generate table from mixed_availability.json."""
    if not ma_data:
        return "", ""

    summary = ma_data.get("summary_by_r", {})
    rows_md = []
    rows_tex = []

    rows_md.append("\n## Table 3: Mixed-Availability Experiment (Mean ± SD over 10 seeds)\n")
    rows_md.append("| r (mask fraction) | Strategy | AUC | F1 |")
    rows_md.append("|-------------------|----------|-----|-----|")

    rows_tex.append(r"\begin{table}[ht]")
    rows_tex.append(r"\centering")
    rows_tex.append(r"\caption{Mixed-availability experiment (mean $\pm$ SD)}")
    rows_tex.append(r"\begin{tabular}{llcc}")
    rows_tex.append(r"\toprule")
    rows_tex.append(r"$r$ & Strategy & AUC & F1 \\")
    rows_tex.append(r"\midrule")

    key_strategies = [
        "Availability-conditioned",
        "Fixed-weight (with-clinical)",
        "Fixed-weight (without-clinical)",
        "Confidence-weighted (paper)",
        "Equal-weight average",
        "M1 (clinical) alone",
    ]

    for r_str, strats in summary.items():
        for name in key_strategies:
            if name in strats:
                vals = strats[name]
                auc = f"{vals['auc_mean']:.4f}±{vals['auc_std']:.4f}"
                f1 = f"{vals['f1_mean']:.4f}±{vals['f1_std']:.4f}"
                rows_md.append(f"| {r_str} | {name} | {auc} | {f1} |")
                rows_tex.append(f"{r_str} & {name} & {auc} & {f1} \\\\")
        rows_tex.append(r"\midrule")

    rows_tex.append(r"\bottomrule")
    rows_tex.append(r"\end{tabular}")
    rows_tex.append(r"\end{table}")

    return "\n".join(rows_md), "\n".join(rows_tex)


def make_threshold_table(tc_data):
    """Generate table from threshold_calibration.json."""
    if not tc_data:
        return "", ""

    summary = tc_data.get("summary", {})
    rows_md = []
    rows_tex = []

    rows_md.append("\n## Table 4: Threshold Calibration (Mean ± SD over 10 seeds)\n")
    rows_md.append("| Cohort | Approach | F1 | Brier |")
    rows_md.append("|--------|----------|----|-------|")

    rows_tex.append(r"\begin{table}[ht]")
    rows_tex.append(r"\centering")
    rows_tex.append(r"\caption{Threshold calibration (mean $\pm$ SD)}")
    rows_tex.append(r"\begin{tabular}{llcc}")
    rows_tex.append(r"\toprule")
    rows_tex.append(r"Cohort & Approach & F1 & Brier \\")
    rows_tex.append(r"\midrule")

    for cohort, approaches in summary.items():
        for approach, vals in approaches.items():
            f1 = f"{vals['f1_mean']:.4f}±{vals['f1_std']:.4f}"
            brier = f"{vals['brier_mean']:.4f}±{vals['brier_std']:.4f}"
            rows_md.append(f"| {cohort} | {approach} | {f1} | {brier} |")
            rows_tex.append(f"{cohort} & {approach} & {f1} & {brier} \\\\")

    rows_tex.append(r"\bottomrule")
    rows_tex.append(r"\end{tabular}")
    rows_tex.append(r"\end{table}")

    return "\n".join(rows_md), "\n".join(rows_tex)


def make_forest_plot(data, metric, filename, title):
    """Generate a forest plot for the given metric from multiseed data."""
    if not data:
        print(f"[SKIP] No data for forest plot: {filename}")
        return

    summary = data.get("summary", {})
    names = list(summary.keys())
    means = [summary[n][f"{metric}_mean"] for n in names]
    stds = [summary[n][f"{metric}_std"] for n in names]

    fig, ax = plt.subplots(figsize=(10, max(6, len(names) * 0.5)))

    y_pos = np.arange(len(names))
    ax.errorbar(means, y_pos, xerr=stds, fmt='o', capsize=4,
                color='#2196F3', ecolor='#555', markersize=6, linewidth=1.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel(f"{metric.upper()} (mean ± SD over 10 seeds)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    ax.invert_yaxis()

    # Add value labels
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(m + s + 0.005, i, f"{m:.4f}±{s:.4f}", va='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved: {RESULTS_DIR / filename}")


def main():
    print("=" * 70)
    print("  GENERATING TABLES AND FOREST PLOTS")
    print("=" * 70)

    # Load all results
    uq_data = load_json("uq_eval.json")
    ms_data = load_json("multiseed.json")
    ma_data = load_json("mixed_availability.json")
    tc_data = load_json("threshold_calibration.json")

    # Generate tables
    md_parts = ["# Research Results\n"]
    tex_parts = [r"% Auto-generated tables for IEEE paper", ""]

    uq_md, uq_tex = make_uq_table(uq_data)
    ms_md, ms_tex = make_multiseed_table(ms_data)
    ma_md, ma_tex = make_mixed_avail_table(ma_data)
    tc_md, tc_tex = make_threshold_table(tc_data)

    md_parts.extend([uq_md, ms_md, ma_md, tc_md])
    tex_parts.extend([uq_tex, "", ms_tex, "", ma_tex, "", tc_tex])

    # Write tables.md
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = RESULTS_DIR / "tables.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_parts))
    print(f"[OK] Saved: {md_path}")

    # Write tables.tex
    tex_path = RESULTS_DIR / "tables.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_parts))
    print(f"[OK] Saved: {tex_path}")

    # Generate forest plots
    make_forest_plot(ms_data, "auc", "forest_auc.png",
                     "Forest Plot — AUC (10-Seed Repeated Hold-Out)")
    make_forest_plot(ms_data, "f1", "forest_f1.png",
                     "Forest Plot — F1 Score (10-Seed Repeated Hold-Out)")

    print("\n[OK] All tables and plots generated.")


if __name__ == "__main__":
    main()
