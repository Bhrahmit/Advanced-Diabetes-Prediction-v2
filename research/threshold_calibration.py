#!/usr/bin/env python3
"""
threshold_calibration.py — Per-branch threshold calibration experiment (Task 4).

The Pima F1 collapse (0.03 vs 0.665) is a threshold problem, not a ranking
problem (AUC is unaffected). This experiment:

  1. For each weighting branch, tunes the decision threshold on TRAINING split
     only (F1-max, and separately Youden's J)
  2. Re-evaluates all cohorts with tuned per-branch thresholds instead of flat 0.5
  3. Also reports Platt scaling / isotonic recalibration with Brier before/after
  4. Runs across the same 10 seeds

Output: research/results/threshold_calibration.json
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
    accuracy_score, roc_curve, precision_recall_curve,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research.cohorts import (
    load_clinical, load_brfss, load_pima,
    build_brfss_from_clinical, build_pima_from_clinical,
    CLINICAL_FEATURES, BRFSS_FEATURES, PIMA_FEATURES,
)
from research.multiseed import (
    train_clinical_model, train_brfss_model, train_pima_model,
    train_meta_model, SEEDS,
)
from research.stats_uq import nadeau_bengio_ttest

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Fixed weights from app.py
W1_WITH = 0.40;  W2_WITH = 0.35;  W3_WITH = 0.25
W1_WITHOUT = 0.25; W2_WITHOUT = 0.40; W3_WITHOUT = 0.35


def find_optimal_threshold_f1(y_true, y_prob):
    """Find threshold that maximises F1 on the given data."""
    thresholds = np.linspace(0.01, 0.99, 200)
    best_f1 = 0
    best_t = 0.5
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return best_t, best_f1


def find_optimal_threshold_youden(y_true, y_prob):
    """Find threshold that maximises Youden's J (sensitivity + specificity - 1)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    return float(thresholds[best_idx]), float(j_scores[best_idx])


def platt_scale(y_train, prob_train, prob_test):
    """Apply Platt scaling (logistic regression) to calibrate probabilities."""
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr.fit(prob_train.reshape(-1, 1), y_train)
    return lr.predict_proba(prob_test.reshape(-1, 1))[:, 1]


def isotonic_calibrate(y_train, prob_train, prob_test):
    """Apply isotonic regression calibration."""
    ir = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
    ir.fit(prob_train, y_train)
    return ir.predict(prob_test)


def evaluate_cohort(y_true, prob_ensemble, threshold=0.5):
    """Evaluate a single cohort at a given threshold."""
    preds = (prob_ensemble >= threshold).astype(int)
    try:
        auc = roc_auc_score(y_true, prob_ensemble)
    except ValueError:
        auc = float('nan')
    f1 = f1_score(y_true, preds, zero_division=0)
    brier = brier_score_loss(y_true, prob_ensemble)
    acc = accuracy_score(y_true, preds)
    return {
        "auc": round(auc, 4), "f1": round(f1, 4),
        "brier": round(brier, 4), "accuracy": round(acc, 4),
        "threshold": round(threshold, 4),
    }


def run_one_seed(seed, verbose=True):
    """Run threshold calibration for one seed."""
    if verbose:
        print(f"\n--- Seed {seed} ---")

    # Load all datasets
    X_tr_clin, X_te_clin, y_tr_clin, y_te_clin, df_clin = load_clinical(random_state=seed)
    X_tr_brfss, X_te_brfss, y_tr_brfss, y_te_brfss, _ = load_brfss(random_state=seed)
    X_tr_pima, X_te_pima, y_tr_pima, y_te_pima, _ = load_pima(random_state=seed)

    # Retrain specialists
    model_clin, scaler_clin = train_clinical_model(X_tr_clin, y_tr_clin)
    model_brfss = train_brfss_model(X_tr_brfss, y_tr_brfss)
    model_pima = train_pima_model(X_tr_pima, y_tr_pima)
    meta_model = train_meta_model(
        model_clin, scaler_clin, model_brfss, model_pima,
        X_tr_clin, y_tr_clin, df_clin
    )

    seed_result = {}

    # ── Clinical cohort ──────────────────────────────────────────────────
    # Training split predictions (for threshold tuning)
    X_tr_scaled = scaler_clin.transform(X_tr_clin)
    prob_m1_tr = model_clin.predict_proba(X_tr_scaled)[:, 1]

    brfss_tr = [build_brfss_from_clinical(df_clin.loc[i]) for i in X_tr_clin.index]
    prob_m2_tr = model_brfss.predict_proba(pd.DataFrame(brfss_tr, columns=BRFSS_FEATURES))[:, 1]

    pima_tr = [build_pima_from_clinical(df_clin.loc[i]) for i in X_tr_clin.index]
    prob_m3_tr = model_pima.predict_proba(pd.DataFrame(pima_tr, columns=PIMA_FEATURES))[:, 1]

    # Without-clinical ensemble on training split
    ens_tr_without = W1_WITHOUT * prob_m1_tr + W2_WITHOUT * prob_m2_tr + W3_WITHOUT * prob_m3_tr

    # Test split predictions
    X_te_scaled = scaler_clin.transform(X_te_clin)
    prob_m1_te = model_clin.predict_proba(X_te_scaled)[:, 1]

    brfss_te = [build_brfss_from_clinical(df_clin.loc[i]) for i in X_te_clin.index]
    prob_m2_te = model_brfss.predict_proba(pd.DataFrame(brfss_te, columns=BRFSS_FEATURES))[:, 1]

    pima_te = [build_pima_from_clinical(df_clin.loc[i]) for i in X_te_clin.index]
    prob_m3_te = model_pima.predict_proba(pd.DataFrame(pima_te, columns=PIMA_FEATURES))[:, 1]

    ens_te_without = W1_WITHOUT * prob_m1_te + W2_WITHOUT * prob_m2_te + W3_WITHOUT * prob_m3_te
    y_true_clin = y_te_clin.values

    # Tune thresholds on TRAINING split
    t_f1, _ = find_optimal_threshold_f1(y_tr_clin.values, ens_tr_without)
    t_youden, _ = find_optimal_threshold_youden(y_tr_clin.values, ens_tr_without)

    # Platt scaling
    ens_te_platt = platt_scale(y_tr_clin.values, ens_tr_without, ens_te_without)
    # Isotonic
    ens_te_iso = isotonic_calibrate(y_tr_clin.values, ens_tr_without, ens_te_without)

    seed_result["clinical"] = {
        "baseline_0.5": evaluate_cohort(y_true_clin, ens_te_without, 0.5),
        "f1_max_threshold": evaluate_cohort(y_true_clin, ens_te_without, t_f1),
        "youden_threshold": evaluate_cohort(y_true_clin, ens_te_without, t_youden),
        "platt_scaled": evaluate_cohort(y_true_clin, ens_te_platt, 0.5),
        "isotonic_scaled": evaluate_cohort(y_true_clin, ens_te_iso, 0.5),
        "tuned_threshold_f1": round(t_f1, 4),
        "tuned_threshold_youden": round(t_youden, 4),
        "brier_before_platt": round(brier_score_loss(y_true_clin, ens_te_without), 4),
        "brier_after_platt": round(brier_score_loss(y_true_clin, ens_te_platt), 4),
        "brier_after_isotonic": round(brier_score_loss(y_true_clin, ens_te_iso), 4),
    }

    # ── Pima cohort (the one with the F1 collapse) ───────────────────────
    prob_m3_pima_te = model_pima.predict_proba(X_te_pima)[:, 1]
    y_true_pima = y_te_pima.values

    # For the ensemble on Pima: M1/M2 are degraded (defaulted features)
    from research.cohorts import _engineer_pima_features
    pima_df_full = pd.concat([X_tr_pima, X_te_pima])

    # Build M1/M2 approximations from Pima rows
    from training.stress_test_pima import _pima_to_clinical_row, _pima_to_brfss_row
    pima_orig = pd.read_csv(BASE_DIR / "Dataset" / "pima_indians_diabetes.csv",
                            header=None,
                            names=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                                   'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'])
    # Re-impute (leaky way, same as original for comparison)
    for col in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']:
        pima_orig[col] = pima_orig[col].replace(0, np.nan)
        pima_orig[col] = pima_orig[col].fillna(pima_orig[col].median())
    pima_orig = _engineer_pima_features(pima_orig)

    clin_rows_pima = [_pima_to_clinical_row(pima_orig.iloc[i]) for i in X_te_pima.index]
    clin_df_pima = pd.DataFrame(clin_rows_pima, columns=CLINICAL_FEATURES)
    prob_m1_pima = model_clin.predict_proba(scaler_clin.transform(clin_df_pima))[:, 1]

    brfss_rows_pima = [_pima_to_brfss_row(pima_orig.iloc[i]) for i in X_te_pima.index]
    brfss_df_pima = pd.DataFrame(brfss_rows_pima, columns=BRFSS_FEATURES)
    prob_m2_pima = model_brfss.predict_proba(brfss_df_pima)[:, 1]

    ens_pima = W1_WITHOUT * prob_m1_pima + W2_WITHOUT * prob_m2_pima + W3_WITHOUT * prob_m3_pima_te

    # Tune on Pima TRAINING split
    prob_m3_pima_tr = model_pima.predict_proba(X_tr_pima)[:, 1]
    clin_rows_pima_tr = [_pima_to_clinical_row(pima_orig.iloc[i]) for i in X_tr_pima.index]
    prob_m1_pima_tr = model_clin.predict_proba(
        scaler_clin.transform(pd.DataFrame(clin_rows_pima_tr, columns=CLINICAL_FEATURES)))[:, 1]
    brfss_rows_pima_tr = [_pima_to_brfss_row(pima_orig.iloc[i]) for i in X_tr_pima.index]
    prob_m2_pima_tr = model_brfss.predict_proba(
        pd.DataFrame(brfss_rows_pima_tr, columns=BRFSS_FEATURES))[:, 1]

    ens_pima_tr = W1_WITHOUT * prob_m1_pima_tr + W2_WITHOUT * prob_m2_pima_tr + W3_WITHOUT * prob_m3_pima_tr

    t_f1_pima, _ = find_optimal_threshold_f1(y_tr_pima.values, ens_pima_tr)
    t_youden_pima, _ = find_optimal_threshold_youden(y_tr_pima.values, ens_pima_tr)

    ens_pima_platt = platt_scale(y_tr_pima.values, ens_pima_tr, ens_pima)
    ens_pima_iso = isotonic_calibrate(y_tr_pima.values, ens_pima_tr, ens_pima)

    seed_result["pima"] = {
        "baseline_0.5": evaluate_cohort(y_true_pima, ens_pima, 0.5),
        "f1_max_threshold": evaluate_cohort(y_true_pima, ens_pima, t_f1_pima),
        "youden_threshold": evaluate_cohort(y_true_pima, ens_pima, t_youden_pima),
        "platt_scaled": evaluate_cohort(y_true_pima, ens_pima_platt, 0.5),
        "isotonic_scaled": evaluate_cohort(y_true_pima, ens_pima_iso, 0.5),
        "m3_solo_0.5": evaluate_cohort(y_true_pima, prob_m3_pima_te, 0.5),
        "tuned_threshold_f1": round(t_f1_pima, 4),
        "tuned_threshold_youden": round(t_youden_pima, 4),
        "brier_before_platt": round(brier_score_loss(y_true_pima, ens_pima), 4),
        "brier_after_platt": round(brier_score_loss(y_true_pima, ens_pima_platt), 4),
        "brier_after_isotonic": round(brier_score_loss(y_true_pima, ens_pima_iso), 4),
    }

    # ── BRFSS cohort ─────────────────────────────────────────────────────
    prob_m2_brfss_te = model_brfss.predict_proba(X_te_brfss)[:, 1]
    y_true_brfss = y_te_brfss.values

    seed_result["brfss"] = {
        "m2_solo_0.5": evaluate_cohort(y_true_brfss, prob_m2_brfss_te, 0.5),
    }

    if verbose:
        p_base = seed_result["pima"]["baseline_0.5"]["f1"]
        p_tuned = seed_result["pima"]["f1_max_threshold"]["f1"]
        p_platt = seed_result["pima"]["platt_scaled"]["f1"]
        print(f"  Pima F1: baseline={p_base}  f1-tuned={p_tuned}  "
              f"platt={p_platt}  threshold={t_f1_pima:.3f}")

    return seed_result


def main():
    print("=" * 70)
    print("  THRESHOLD CALIBRATION EXPERIMENT")
    print("  10 seeds × {clinical, pima, brfss} cohorts")
    print("=" * 70)

    all_results = {}
    for seed in SEEDS:
        all_results[seed] = run_one_seed(seed, verbose=True)

    # Aggregate
    print("\n" + "=" * 70)
    print("  AGGREGATED RESULTS (mean ± SD)")
    print("=" * 70)

    cohorts = ["clinical", "pima"]
    approaches = ["baseline_0.5", "f1_max_threshold", "youden_threshold",
                   "platt_scaled", "isotonic_scaled"]

    summary = {}
    for cohort in cohorts:
        summary[cohort] = {}
        for approach in approaches:
            f1_vals = [all_results[s][cohort][approach]["f1"] for s in SEEDS
                       if approach in all_results[s][cohort]]
            auc_vals = [all_results[s][cohort][approach]["auc"] for s in SEEDS
                        if approach in all_results[s][cohort]]
            brier_vals = [all_results[s][cohort][approach]["brier"] for s in SEEDS
                          if approach in all_results[s][cohort]]

            if f1_vals:
                summary[cohort][approach] = {
                    "f1_mean": round(np.mean(f1_vals), 4),
                    "f1_std": round(np.std(f1_vals), 4),
                    "auc_mean": round(np.mean(auc_vals), 4),
                    "auc_std": round(np.std(auc_vals), 4),
                    "brier_mean": round(np.mean(brier_vals), 4),
                    "brier_std": round(np.std(brier_vals), 4),
                    "f1_values": [round(v, 4) for v in f1_vals],
                }
                print(f"  {cohort:10s} {approach:25s}  "
                      f"F1={summary[cohort][approach]['f1_mean']:.4f}±"
                      f"{summary[cohort][approach]['f1_std']:.4f}  "
                      f"Brier={summary[cohort][approach]['brier_mean']:.4f}")

    # Pima-specific: does threshold tuning fix the F1 collapse?
    if "pima" in summary:
        print("\n--- Pima F1 collapse fix assessment ---")
        baseline = summary["pima"].get("baseline_0.5", {})
        tuned = summary["pima"].get("f1_max_threshold", {})
        platt = summary["pima"].get("platt_scaled", {})
        print(f"  Baseline (t=0.5):     F1={baseline.get('f1_mean', '?')} "
              f"Brier={baseline.get('brier_mean', '?')}")
        print(f"  F1-max threshold:     F1={tuned.get('f1_mean', '?')} "
              f"Brier={tuned.get('brier_mean', '?')}")
        print(f"  Platt scaling:        F1={platt.get('f1_mean', '?')} "
              f"Brier={platt.get('brier_mean', '?')}")

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = {
        "description": "Per-branch threshold calibration across 10 seeds",
        "seeds": SEEDS,
        "summary": summary,
        "per_seed": {str(s): v for s, v in all_results.items()},
    }

    out_path = RESULTS_DIR / "threshold_calibration.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n[OK] Saved: {out_path}")
    return output


if __name__ == "__main__":
    main()
