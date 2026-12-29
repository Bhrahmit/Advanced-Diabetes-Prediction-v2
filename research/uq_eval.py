#!/usr/bin/env python3
"""
uq_eval.py — Single-split evaluation with B=2000 bootstrap.

Key function: strategies(P, comp, has_lab, meta_model)
  Returns dict of strategy_name → ensemble probabilities.

Evaluates all ensemble strategies on the clinical test split with
bootstrap confidence intervals, DeLong tests, and McNemar tests.
"""

import json
import sys
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, f1_score, brier_score_loss,
    accuracy_score, average_precision_score,
)

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research.cohorts import (
    load_clinical, build_brfss_from_clinical, build_pima_from_clinical,
    CLINICAL_FEATURES, BRFSS_FEATURES, PIMA_FEATURES,
)
from research.baselines import findrisc_predict_array, ada_predict_array
from research.stats_uq import bootstrap_ci, delong_test, mcnemar_test, holm_correction

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Fixed weights from app.py
W1_WITH = 0.40;  W2_WITH = 0.35;  W3_WITH = 0.25
W1_WITHOUT = 0.25; W2_WITHOUT = 0.40; W3_WITHOUT = 0.35


def confidence_weighted_ensemble(prob_m1, prob_m2, prob_m3,
                                  m1_cov, m2_cov, m3_cov):
    """
    Exact replica of app/main.py lines 93–130 (confidence_weighted_ensemble).

    Formula:
      confidence_i = 2 * |prob_i - 0.5|
      ew_i = coverage_i * (confidence_i + 0.05)
      w_i = ew_i / sum(ew_j)
      result = sum(w_i * prob_i)
    """
    prob_m1 = np.asarray(prob_m1, dtype=float)
    prob_m2 = np.asarray(prob_m2, dtype=float)
    prob_m3 = np.asarray(prob_m3, dtype=float)

    conf1 = 2.0 * np.abs(prob_m1 - 0.5)
    conf2 = 2.0 * np.abs(prob_m2 - 0.5)
    conf3 = 2.0 * np.abs(prob_m3 - 0.5)

    eps = 0.05
    ew1 = m1_cov * (conf1 + eps)
    ew2 = m2_cov * (conf2 + eps)
    ew3 = m3_cov * (conf3 + eps)

    total = np.maximum(ew1 + ew2 + ew3, 1e-10)

    w1 = ew1 / total
    w2 = ew2 / total
    w3 = ew3 / total

    return w1 * prob_m1 + w2 * prob_m2 + w3 * prob_m3


def strategies(prob_m1, prob_m2, prob_m3, has_lab, meta_model=None,
               m1_cov=None, m2_cov=None, m3_cov=None):
    """
    Compute all ensemble strategies.

    Parameters
    ----------
    prob_m1, prob_m2, prob_m3 : array-like
        Per-model predicted probabilities.
    has_lab : array-like of bool
        Whether each row has clinical lab values (HbA1c + glucose).
    meta_model : sklearn estimator or None
        Stacked meta-model (logistic regression on [p1, p2, p3]).
    m1_cov, m2_cov, m3_cov : float or array-like
        Field coverage fractions for confidence-weighted scheme.
        If None, defaults are used based on has_lab.

    Returns
    -------
    dict : {strategy_name: probabilities_array}
    """
    prob_m1 = np.asarray(prob_m1, dtype=float)
    prob_m2 = np.asarray(prob_m2, dtype=float)
    prob_m3 = np.asarray(prob_m3, dtype=float)
    has_lab = np.asarray(has_lab, dtype=bool)

    n = len(prob_m1)
    result = {}

    # 1. M1 alone
    result["M1 (clinical) alone"] = prob_m1.copy()

    # 2. Fixed-weight with-clinical
    result["Fixed-weight (with-clinical)"] = (
        W1_WITH * prob_m1 + W2_WITH * prob_m2 + W3_WITH * prob_m3
    )

    # 3. Fixed-weight without-clinical
    result["Fixed-weight (without-clinical)"] = (
        W1_WITHOUT * prob_m1 + W2_WITHOUT * prob_m2 + W3_WITHOUT * prob_m3
    )

    # 4. Availability-conditioned rule (the switch)
    prob_avail = np.where(
        has_lab,
        W1_WITH * prob_m1 + W2_WITH * prob_m2 + W3_WITH * prob_m3,
        W1_WITHOUT * prob_m1 + W2_WITHOUT * prob_m2 + W3_WITHOUT * prob_m3,
    )
    result["Availability-conditioned"] = prob_avail

    # 5. Equal-weight average
    result["Equal-weight average"] = (prob_m1 + prob_m2 + prob_m3) / 3.0

    # 6. Stacked meta-model
    if meta_model is not None:
        meta_input = np.column_stack([prob_m1, prob_m2, prob_m3])
        prob_stacked = meta_model.predict_proba(meta_input)[:, 1]
        result["Stacked meta-model"] = prob_stacked

    # 7. Route-to-most-complete (use M1 when labs present, else equal-weight M2+M3)
    prob_route = np.where(
        has_lab,
        prob_m1,  # M1 dominates when it has labs
        0.5 * prob_m2 + 0.5 * prob_m3,
    )
    result["Route-to-most-complete"] = prob_route

    # 8. Confidence-weighted (paper) — exact formula from app/main.py
    if m1_cov is None:
        m1_cov = np.where(has_lab, 9.0 / 9.0, 7.0 / 9.0)
    if m2_cov is None:
        m2_cov = np.full(n, 3.0 / 14.0)
    if m3_cov is None:
        m3_cov = np.where(has_lab, 8.0 / 13.0, 5.0 / 13.0)

    result["Confidence-weighted (paper)"] = confidence_weighted_ensemble(
        prob_m1, prob_m2, prob_m3, m1_cov, m2_cov, m3_cov
    )

    return result


def evaluate_single_split(B=2000):
    """Run full evaluation on the clinical test split with bootstrap CIs."""

    print("=" * 70)
    print("  UQ EVALUATION — Single Split with Bootstrap CIs")
    print("=" * 70)

    # Load data and models
    X_train, X_test, y_train, y_test, df_clin = load_clinical()
    y_true = y_test.values

    model_clinical = joblib.load(MODELS_DIR / "diabetes_model.pkl")
    scaler = joblib.load(MODELS_DIR / "diabetes_scaler.pkl")
    model_brfss = joblib.load(MODELS_DIR / "brfss_model.pkl")
    model_pima = joblib.load(MODELS_DIR / "pima_model.pkl")

    meta_model = None
    try:
        meta_model = joblib.load(MODELS_DIR / "stacked_meta_model.pkl")
        print("[OK] Stacked meta-model loaded")
    except Exception:
        print("[WARN] No stacked meta-model")

    # Generate per-model predictions on the test split
    X_test_scaled = scaler.transform(X_test)
    prob_m1 = model_clinical.predict_proba(X_test_scaled)[:, 1]

    # M2: approximate BRFSS features from clinical
    brfss_rows = [build_brfss_from_clinical(df_clin.loc[i]) for i in X_test.index]
    brfss_df = pd.DataFrame(brfss_rows, columns=BRFSS_FEATURES)
    prob_m2 = model_brfss.predict_proba(brfss_df)[:, 1]

    # M3: approximate Pima features from clinical
    pima_rows = [build_pima_from_clinical(df_clin.loc[i]) for i in X_test.index]
    pima_df = pd.DataFrame(pima_rows, columns=PIMA_FEATURES)
    prob_m3 = model_pima.predict_proba(pima_df)[:, 1]

    # Clinical dataset doesn't have HbA1c/glucose → has_lab = False for all rows
    has_lab = np.zeros(len(y_true), dtype=bool)

    # Check if original dataset has HbA1c_level / blood_glucose_level columns
    if "HbA1c_level" in df_clin.columns and "blood_glucose_level" in df_clin.columns:
        test_df = df_clin.loc[X_test.index]
        has_lab = (
            test_df["HbA1c_level"].notna() &
            test_df["blood_glucose_level"].notna()
        ).values

    print(f"\nTest set: {len(y_true)} samples, {y_true.sum()} positive "
          f"({y_true.mean()*100:.1f}%)")
    print(f"Rows with lab values: {has_lab.sum()}")

    # Compute all strategies
    strats = strategies(prob_m1, prob_m2, prob_m3, has_lab, meta_model)

    # Add baselines
    test_df_for_baselines = df_clin.loc[X_test.index]
    findrisc_prob, _ = findrisc_predict_array(test_df_for_baselines)
    ada_prob, _ = ada_predict_array(test_df_for_baselines)
    strats["FINDRISC (partial)"] = findrisc_prob
    strats["ADA Risk Test"] = ada_prob

    # Evaluate each strategy with bootstrap CIs
    print(f"\nRunning B={B} bootstrap for each strategy...\n")

    all_results = {}

    for name, probs in strats.items():
        preds = (probs >= 0.5).astype(int)

        # Point estimates
        try:
            auc = roc_auc_score(y_true, probs)
        except ValueError:
            auc = float('nan')
        f1 = f1_score(y_true, preds, zero_division=0)
        brier = brier_score_loss(y_true, probs)
        acc = accuracy_score(y_true, preds)
        ap = average_precision_score(y_true, probs)

        # Bootstrap CIs
        _, auc_lo, auc_hi, _ = bootstrap_ci(
            y_true, probs, roc_auc_score, B=B, random_state=42
        )

        def _f1_from_prob(yt, ys):
            return f1_score(yt, (ys >= 0.5).astype(int), zero_division=0)

        _, f1_lo, f1_hi, _ = bootstrap_ci(
            y_true, probs, _f1_from_prob, B=B, random_state=42
        )

        _, brier_lo, brier_hi, _ = bootstrap_ci(
            y_true, probs, brier_score_loss, B=B, random_state=42
        )

        entry = {
            "auc": round(auc, 4),
            "auc_ci": [round(auc_lo, 4), round(auc_hi, 4)],
            "f1": round(f1, 4),
            "f1_ci": [round(f1_lo, 4), round(f1_hi, 4)],
            "brier": round(brier, 4),
            "brier_ci": [round(brier_lo, 4), round(brier_hi, 4)],
            "accuracy": round(acc, 4),
            "avg_precision": round(ap, 4),
        }

        all_results[name] = entry
        print(f"  {name:40s}  AUC={auc:.4f} [{auc_lo:.4f},{auc_hi:.4f}]  "
              f"F1={f1:.4f} [{f1_lo:.4f},{f1_hi:.4f}]")

    # DeLong tests: compare each strategy against M1 alone
    print("\n--- DeLong tests (vs M1 alone) ---")
    m1_probs = strats["M1 (clinical) alone"]
    delong_results = {}
    for name, probs in strats.items():
        if name == "M1 (clinical) alone":
            continue
        try:
            _, _, z, p = delong_test(y_true, probs, m1_probs)
            delong_results[name] = {"z": round(z, 4), "p": round(p, 6)}
            print(f"  {name:40s}  z={z:+.3f}  p={p:.6f}")
        except Exception as e:
            delong_results[name] = {"z": None, "p": None, "error": str(e)}

    # Holm correction
    p_values = {k: v["p"] for k, v in delong_results.items() if v["p"] is not None}
    holm_results = holm_correction(p_values)

    print("\n--- Holm-corrected p-values ---")
    for r in holm_results:
        print(f"  {r['name']:40s}  p_adj={r['p_adjusted']:.6f}  "
              f"reject={r['reject']}")

    # McNemar tests
    print("\n--- McNemar tests (vs M1 alone) ---")
    m1_preds = (m1_probs >= 0.5).astype(int)
    mcnemar_results = {}
    for name, probs in strats.items():
        if name == "M1 (clinical) alone":
            continue
        preds = (probs >= 0.5).astype(int)
        b, c, chi2, p = mcnemar_test(y_true, m1_preds, preds)
        mcnemar_results[name] = {
            "b": b, "c": c, "chi2": round(chi2, 4), "p": round(p, 6)
        }

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = {
        "description": "Single-split UQ evaluation with B=2000 bootstrap CIs",
        "test_size": int(len(y_true)),
        "positive_rate": round(float(y_true.mean()), 4),
        "B": B,
        "strategies": all_results,
        "delong_vs_m1": delong_results,
        "holm_correction": [
            {k: v for k, v in r.items()} for r in holm_results
        ],
        "mcnemar_vs_m1": mcnemar_results,
    }

    out_path = RESULTS_DIR / "uq_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n[OK] Saved: {out_path}")
    return output


if __name__ == "__main__":
    evaluate_single_split(B=2000)
