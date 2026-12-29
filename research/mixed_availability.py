#!/usr/bin/env python3
"""
mixed_availability.py — Mixed-availability cohort experiment (Task 3).

Problem: the availability switch is currently only tested on cohorts where
one branch never fires (clinical rows always have labs, Pima/BRFSS never do).
The switch has never been evaluated on a cohort where BOTH branches fire.

Approach:
  - Use the clinical test split
  - Randomly mask HbA1c + blood_glucose_level for a fraction r of cases,
    masking to the exact defaults app.py uses for unsupplied fields
  - Sweep r in [0.0, 0.25, 0.5, 0.75, 1.0]
  - At each r, evaluate all strategies
  - Repeat over 10 seeds (retraining specialists per seed)
  - Report mean ± SD and Nadeau-Bengio corrected p-values

Output: research/results/mixed_availability.json
"""

import json
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, f1_score, brier_score_loss,
    accuracy_score, average_precision_score,
)

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research.cohorts import (
    load_clinical, build_brfss_from_clinical, build_pima_from_clinical,
    build_pima_from_clinical_with_labs,
    CLINICAL_FEATURES, BRFSS_FEATURES, PIMA_FEATURES,
)
from research.baselines import findrisc_predict_array, ada_predict_array
from research.uq_eval import strategies, confidence_weighted_ensemble
from research.multiseed import (
    train_clinical_model, train_brfss_model, train_pima_model,
    train_meta_model, SEEDS,
)
from research.stats_uq import nadeau_bengio_ttest, holm_correction

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

MASK_FRACTIONS = [0.0, 0.25, 0.5, 0.75, 1.0]

# Defaults from app.py for masked fields
GLUCOSE_DEFAULT = 117.0   # Pima dataset median
HBAIC_DEFAULT = None       # not used by any model directly


def evaluate_at_r(r, seed, df_clin, X_test, y_test,
                  model_clin, scaler_clin, model_brfss, model_pima, meta_model):
    """Evaluate all strategies at masking fraction r."""
    rng = np.random.RandomState(seed * 1000 + int(r * 100))
    n = len(y_test)
    y_true = y_test.values

    # Determine which rows have labs masked
    n_mask = int(round(r * n))
    mask_indices = rng.choice(n, size=n_mask, replace=False)
    has_lab = np.ones(n, dtype=bool)
    has_lab[mask_indices] = False

    # M1 prediction (clinical model doesn't use HbA1c/glucose directly — 
    # those are not in CLINICAL_FEATURES, so M1 is unchanged by masking)
    X_test_scaled = scaler_clin.transform(X_test)
    prob_m1 = model_clin.predict_proba(X_test_scaled)[:, 1]

    # M2 prediction (BRFSS doesn't use lab values either — unchanged)
    brfss_rows = [build_brfss_from_clinical(df_clin.loc[i]) for i in X_test.index]
    brfss_df = pd.DataFrame(brfss_rows, columns=BRFSS_FEATURES)
    prob_m2 = model_brfss.predict_proba(brfss_df)[:, 1]

    # M3 prediction (Pima DOES use Glucose — masking matters here)
    # When labs are present: use blood_glucose_level from the dataset
    # When masked: use default 117.0
    pima_rows = []
    test_indices = list(X_test.index)
    for j, idx in enumerate(test_indices):
        row = df_clin.loc[idx]
        if has_lab[j] and "blood_glucose_level" in df_clin.columns:
            gluc = row.get("blood_glucose_level", None)
            if gluc is not None and not (isinstance(gluc, float) and np.isnan(gluc)):
                pima_rows.append(build_pima_from_clinical(row, glucose=float(gluc)))
            else:
                pima_rows.append(build_pima_from_clinical(row))
        else:
            pima_rows.append(build_pima_from_clinical(row))  # uses default 117.0

    pima_df = pd.DataFrame(pima_rows, columns=PIMA_FEATURES)
    prob_m3 = model_pima.predict_proba(pima_df)[:, 1]

    # Coverage fractions for confidence-weighted scheme
    # When labs are present: M3 gets glucose → higher coverage
    m1_cov = np.full(n, 7.0 / 9.0)  # M1 never uses labs directly
    m2_cov = np.full(n, 3.0 / 14.0)
    m3_cov = np.where(has_lab, 8.0 / 13.0, 5.0 / 13.0)

    # Compute all strategies
    strats = strategies(prob_m1, prob_m2, prob_m3, has_lab, meta_model,
                        m1_cov, m2_cov, m3_cov)

    # Add baselines
    test_df_bl = df_clin.loc[X_test.index]
    findrisc_prob, _ = findrisc_predict_array(test_df_bl)
    ada_prob, _ = ada_predict_array(test_df_bl)
    strats["FINDRISC (partial)"] = findrisc_prob
    strats["ADA Risk Test"] = ada_prob

    # Compute metrics
    result = {}
    for name, probs in strats.items():
        preds = (probs >= 0.5).astype(int)
        try:
            auc = roc_auc_score(y_true, probs)
        except ValueError:
            auc = float('nan')
        f1 = f1_score(y_true, preds, zero_division=0)
        brier = brier_score_loss(y_true, probs)
        acc = accuracy_score(y_true, preds)

        result[name] = {
            "auc": round(auc, 4),
            "f1": round(f1, 4),
            "brier": round(brier, 4),
            "accuracy": round(acc, 4),
        }

    return result


def main():
    print("=" * 70)
    print("  MIXED-AVAILABILITY COHORT EXPERIMENT")
    print("  Sweep r in [0.0, 0.25, 0.5, 0.75, 1.0]")
    print("  10 seeds × 5 fractions = 50 evaluations")
    print("=" * 70)

    all_results = {}

    for seed in SEEDS:
        print(f"\n--- Seed {seed} ---")

        # Load and retrain
        X_tr, X_te, y_tr, y_te, df_clin = load_clinical(random_state=seed)
        X_tr_b, _, y_tr_b, _, _ = load_brfss(random_state=seed)
        X_tr_p, _, y_tr_p, _, _ = load_pima(random_state=seed)

        model_clin, scaler_clin = train_clinical_model(X_tr, y_tr)
        model_brfss = train_brfss_model(X_tr_b, y_tr_b)
        model_pima = train_pima_model(X_tr_p, y_tr_p)
        meta_model = train_meta_model(
            model_clin, scaler_clin, model_brfss, model_pima,
            X_tr, y_tr, df_clin
        )

        n_test = len(y_te)
        n_train = len(y_tr)

        for r in MASK_FRACTIONS:
            key = f"seed={seed},r={r}"
            result = evaluate_at_r(
                r, seed, df_clin, X_te, y_te,
                model_clin, scaler_clin, model_brfss, model_pima, meta_model
            )
            all_results[key] = result
            avail_f1 = result.get("Availability-conditioned", {}).get("f1", "?")
            fixed_w_f1 = result.get("Fixed-weight (with-clinical)", {}).get("f1", "?")
            print(f"  r={r:.2f}  Avail-cond F1={avail_f1}  "
                  f"Fixed-with F1={fixed_w_f1}")

    # Aggregate by r
    print("\n" + "=" * 70)
    print("  AGGREGATED BY MASKING FRACTION")
    print("=" * 70)

    strategy_names = list(all_results[f"seed={SEEDS[0]},r=0.0"].keys())
    metrics = ["auc", "f1", "brier", "accuracy"]

    summary_by_r = {}
    for r in MASK_FRACTIONS:
        r_summary = {}
        for name in strategy_names:
            s = {}
            for m in metrics:
                vals = [all_results[f"seed={seed},r={r}"][name][m] for seed in SEEDS]
                s[f"{m}_mean"] = round(float(np.nanmean(vals)), 4)
                s[f"{m}_std"] = round(float(np.nanstd(vals)), 4)
                s[f"{m}_values"] = vals
            r_summary[name] = s
        summary_by_r[str(r)] = r_summary

        print(f"\n  r = {r}")
        for name in strategy_names:
            s = r_summary[name]
            print(f"    {name:40s}  AUC={s['auc_mean']:.4f}±{s['auc_std']:.4f}  "
                  f"F1={s['f1_mean']:.4f}±{s['f1_std']:.4f}")

    # Nadeau-Bengio: at each r, compare availability-conditioned vs fixed-weight (with)
    print("\n--- Does the switch beat a single fixed weighting? ---")
    nb_results = {}
    for r in MASK_FRACTIONS:
        avail_aucs = summary_by_r[str(r)]["Availability-conditioned"]["auc_values"]
        fixed_aucs = summary_by_r[str(r)]["Fixed-weight (with-clinical)"]["auc_values"]

        t, p, md = nadeau_bengio_ttest(avail_aucs, fixed_aucs, n_train, n_test)
        nb_results[str(r)] = {
            "t": round(t, 4), "p": round(p, 6), "mean_diff_auc": round(md, 4),
            "avail_mean": summary_by_r[str(r)]["Availability-conditioned"]["auc_mean"],
            "fixed_mean": summary_by_r[str(r)]["Fixed-weight (with-clinical)"]["auc_mean"],
        }
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        print(f"  r={r:.2f}: Avail AUC={nb_results[str(r)]['avail_mean']:.4f} vs "
              f"Fixed AUC={nb_results[str(r)]['fixed_mean']:.4f}  "
              f"Δ={md:+.4f}  p={p:.6f} {sig}")

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = {
        "description": "Mixed-availability cohort: clinical test split with random lab masking",
        "mask_fractions": MASK_FRACTIONS,
        "seeds": SEEDS,
        "n_train": n_train,
        "n_test": n_test,
        "summary_by_r": summary_by_r,
        "nb_avail_vs_fixed": nb_results,
        "per_run": {k: v for k, v in all_results.items()},
    }

    out_path = RESULTS_DIR / "mixed_availability.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n[OK] Saved: {out_path}")
    return output


if __name__ == "__main__":
    main()
