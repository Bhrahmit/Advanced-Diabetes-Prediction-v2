# Research — Statistical Design Notes

## Overview

This package implements the statistical evaluation framework for the
three-model diabetes risk ensemble, addressing IEEE reviewer comments
on uncertainty quantification and baseline comparison.

## Experiments

### 1. Single-Split UQ Evaluation (`uq_eval.py`)
- B=2000 bootstrap percentile CIs for AUC, F1, Brier
- DeLong tests for pairwise AUC comparison
- McNemar tests for pairwise error-rate comparison
- Holm-Bonferroni correction for multiple testing

### 2. Multi-Seed Repeated Hold-Out (`multiseed.py`)
- 10 seeds (42–51), retrain all 3 specialists per seed
- Reports mean ± SD across seeds
- Nadeau-Bengio corrected t-tests for significance

### 3. Mixed-Availability Cohort (`mixed_availability.py`)
- Tests the availability-conditioned switch when both branches fire
- Random masking of HbA1c + blood_glucose at rates r = {0, 0.25, 0.5, 0.75, 1.0}
- 10 seeds × 5 fractions = 50 evaluations

### 4. Threshold Calibration (`threshold_calibration.py`)
- F1-max and Youden's J threshold tuning on training split only
- Platt scaling and isotonic recalibration
- Tests whether the Pima F1 collapse is a threshold vs ranking problem

## Baselines
- Partial FINDRISC (Finnish Diabetes Risk Score) — approximated from available fields
- ADA Risk Test (American Diabetes Association) — simplified 7-question version

## Statistical Tests
- **Bootstrap CI**: Percentile method, B=2000
- **DeLong**: Comparing correlated AUCs on the same test set
- **McNemar**: Comparing paired binary predictions
- **Nadeau-Bengio**: Corrected t-test for repeated hold-out
- **Holm-Bonferroni**: Multiple testing correction

## File Structure
```
research/
├── __init__.py
├── cohorts.py               # Dataset loading (mirrors training scripts)
├── baselines.py             # FINDRISC + ADA risk scores
├── stats_uq.py              # Bootstrap CIs, DeLong, McNemar, Holm, NB t-test
├── uq_eval.py               # Single-split UQ evaluation
├── multiseed.py             # 10-seed repeated hold-out
├── mixed_availability.py    # Mixed-availability experiment
├── threshold_calibration.py # Threshold calibration experiment
├── make_tables.py           # Table and plot generation
├── README.md                # This file
└── results/                 # Output directory
    ├── uq_eval.json
    ├── multiseed.json
    ├── mixed_availability.json
    ├── threshold_calibration.json
    ├── tables.md
    ├── tables.tex
    ├── forest_auc.png
    └── forest_f1.png
```

## Reproducibility
- All splits use `random_state=42` (single-split) or seeds 42–51 (multi-seed)
- All experiments use the exact same preprocessing as the training scripts
- No metric definitions, splits, or seeds from the original codebase are changed
