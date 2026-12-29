#!/usr/bin/env python3
"""
stress_test_pima.py — Cross-dataset ensemble stress test & calibration benchmark.

Reproduces the known failure mode where Models 1 & 2 receive only age/bmi
(everything else defaulted) while Model 3 (Pima) runs on its real held-out
test set as ground truth.

Benchmarks 4 ensemble approaches:
  a) Fixed-weight rule (baseline — known to fail)
  b) Stacked logistic-regression meta-model
  c) Fixed-weight + recalibration (Platt scaling on M1 & M2)
  d) Confidence-weighted scheme (field-coverage × prediction confidence)

Runs each approach under TWO conditions:
  - STRESS-TEST: Pima held-out test set, M1 & M2 degraded
  - NORMAL-TEST: Each model's own proper test set with real features

Outputs:
  - outputs/stress_test_per_patient_predictions.csv
  - outputs/stress_test_benchmark.json
  - Printed summary tables

Usage:
    python training/stress_test_pima.py
"""

import json
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score, recall_score, precision_score, roc_auc_score,
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

BASE_DIR   = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

# ── Feature lists (must mirror app.py / evaluate.py exactly) ──────────────
CLINICAL_FEATURES = [
    "age", "bmi", "hypertension", "heart_disease",
    "gender_male", "smoking_risk", "smoking_unknown",
    "age_group", "bmi_category",
]
BRFSS_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "DiffWalk",
    "multi_risk", "age_senior", "poor_health_days", "low_income_no_doc",
]
PIMA_FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
    "BMI", "DiabetesPedigreeFunction", "Age", "glucose_category",
    "bmi_category", "age_group", "glucose_bmi_interaction", "high_pedigree",
]

# Fixed-weight constants (same as app.py)
W1_WITH    = 0.40; W2_WITH    = 0.35; W3_WITH    = 0.25
W1_WITHOUT = 0.25; W2_WITHOUT = 0.40; W3_WITHOUT = 0.35


def _safe_round(val, n=4):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    return round(float(val), n)


# ═══════════════════════════════════════════════════════════════════════════
#  Feature builders: convert a Pima row into M1/M2 feature vectors
#  with everything defaulted except age and bmi (the stress-test condition)
# ═══════════════════════════════════════════════════════════════════════════

def _pima_to_clinical_row(pima_row):
    """Build M1 clinical features from a Pima row (only age + bmi are real)."""
    age = float(pima_row["Age"])
    bmi = float(pima_row["BMI"])

    # Default everything app.py defaults when fields aren't supplied
    hypertension    = 0
    heart_disease   = 0
    gender_male     = 0   # default
    smoking_risk    = 0   # "no info"
    smoking_unknown = 1   # "no info" → 1

    # Age group (same bins as app.py: 0-18, 18-30, 30-45, 45-60, 60-80)
    if age <= 18:   age_group = 0
    elif age <= 30: age_group = 1
    elif age <= 45: age_group = 2
    elif age <= 60: age_group = 3
    else:           age_group = 4

    # BMI category
    if bmi <= 18.5:   bmi_category = 0
    elif bmi <= 25:   bmi_category = 1
    elif bmi <= 30:   bmi_category = 2
    else:             bmi_category = 3

    return [age, bmi, hypertension, heart_disease, gender_male,
            smoking_risk, smoking_unknown, age_group, bmi_category]


def _pima_to_brfss_row(pima_row):
    """Build M2 BRFSS features from a Pima row (only age is used, rest defaulted)."""
    age = int(pima_row["Age"])
    high_bp    = 0
    heart_d    = 0
    multi_risk = high_bp + heart_d
    age_senior = 1 if age >= 60 else 0
    return [
        high_bp, 0, 1, 0, heart_d, 1, 0, 0, 0, 0,
        multi_risk, age_senior, 0, 0,
    ]


# ═══════════════════════════════════════════════════════════════════════════
#  Confidence-weighted ensemble (Step 5)
# ═══════════════════════════════════════════════════════════════════════════

def confidence_weighted_ensemble(prob_m1, prob_m2, prob_m3,
                                  m1_field_coverage, m2_field_coverage, m3_field_coverage):
    """
    Continuous, confidence-conditioned weighting scheme.

    Each model's effective weight = base_weight × field_coverage × confidence

    Parameters:
      prob_m1/m2/m3         : predicted probabilities (scalar or array)
      m1/m2/m3_field_coverage: fraction [0,1] of that model's features that
                               were actually provided (not defaulted)

    The confidence score for each model = 2 * |prob - 0.5|
      - A model predicting 0.05 or 0.95 is confident → weight ≈ 1.0
      - A model stuck at 0.50 (uncertain/uninformed) → weight ≈ 0.0

    Weights are re-normalized to sum to 1.0.
    """
    prob_m1 = np.asarray(prob_m1, dtype=float)
    prob_m2 = np.asarray(prob_m2, dtype=float)
    prob_m3 = np.asarray(prob_m3, dtype=float)

    # Base weights (uniform starting point — let coverage and confidence
    # do the actual differentiation)
    base1, base2, base3 = 1.0, 1.0, 1.0

    # Confidence: how far each model's probability is from 0.5
    conf1 = 2.0 * np.abs(prob_m1 - 0.5)  # range [0, 1]
    conf2 = 2.0 * np.abs(prob_m2 - 0.5)
    conf3 = 2.0 * np.abs(prob_m3 - 0.5)

    # Effective weights = base × coverage × (confidence + small floor)
    # The floor (0.05) prevents a model from being zeroed out entirely
    eps = 0.05
    ew1 = base1 * m1_field_coverage * (conf1 + eps)
    ew2 = base2 * m2_field_coverage * (conf2 + eps)
    ew3 = base3 * m3_field_coverage * (conf3 + eps)

    total = ew1 + ew2 + ew3
    # Avoid division by zero (shouldn't happen with eps, but safety)
    total = np.maximum(total, 1e-10)

    w1 = ew1 / total
    w2 = ew2 / total
    w3 = ew3 / total

    return w1 * prob_m1 + w2 * prob_m2 + w3 * prob_m3


# ═══════════════════════════════════════════════════════════════════════════
#  Metrics computation
# ═══════════════════════════════════════════════════════════════════════════

def compute_all_metrics(y_true, y_pred, y_prob):
    """Compute the full metric suite."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "f1":            _safe_round(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc":       _safe_round(roc_auc_score(y_true, y_prob)),
        "avg_precision": _safe_round(average_precision_score(y_true, y_prob)),
        "accuracy":      _safe_round(accuracy_score(y_true, y_pred)),
        "precision":     _safe_round(precision_score(y_true, y_pred, zero_division=0)),
        "recall":        _safe_round(recall_score(y_true, y_pred, zero_division=0)),
        "brier_score":   _safe_round(brier_score_loss(y_true, y_prob)),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }


def print_metrics_table(results_dict, title):
    """Pretty-print a comparison table."""
    print(f"\n{'='*90}")
    print(f"  {title}")
    print(f"{'='*90}")
    header = f"{'Approach':<35} {'F1':>7} {'AUC':>7} {'AvgP':>7} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'Brier':>7}"
    print(header)
    print("-" * len(header))
    for name, m in results_dict.items():
        print(f"{name:<35} {m['f1']:>7} {m['roc_auc']:>7} {m['avg_precision']:>7} "
              f"{m['accuracy']:>7} {m['precision']:>7} {m['recall']:>7} {m['brier_score']:>7}")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 90)
    print("  ENSEMBLE STRESS TEST & CALIBRATION BENCHMARK")
    print("  Condition: M3 (Pima) has real features; M1 & M2 get only age+bmi defaulted")
    print("=" * 90)

    # ── Load Pima dataset and prepare test split ─────────────────────────
    cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    df = pd.read_csv(BASE_DIR / "Dataset" / "pima_indians_diabetes.csv",
                     header=None, names=cols)

    # Imputation (same as train_pima.py)
    for col in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']:
        df[col] = df[col].replace(0, np.nan)
        df[col] = df[col].fillna(df[col].median())

    # Feature engineering (same as train_pima.py)
    df['glucose_category'] = pd.cut(
        df['Glucose'], bins=[-np.inf, 99.9, 125.9, np.inf], labels=[0, 1, 2]).astype(int)
    df['bmi_category'] = pd.cut(
        df['BMI'], bins=[-np.inf, 18.49, 24.99, 29.99, np.inf], labels=[0, 1, 2, 3]).astype(int)
    df['age_group'] = pd.cut(
        df['Age'], bins=[-np.inf, 29.9, 44.9, 59.9, np.inf], labels=[0, 1, 2, 3]).astype(int)
    df['glucose_bmi_interaction'] = df['Glucose'] * df['BMI']
    df['high_pedigree'] = (df['DiabetesPedigreeFunction'] >= 0.527).astype(int)

    X_pima = df[PIMA_FEATURES]
    y_pima = df["Outcome"]

    X_train_pima, X_test_pima, y_train_pima, y_test_pima = train_test_split(
        X_pima, y_pima, test_size=0.20, random_state=42, stratify=y_pima)

    print(f"\nPima test set: {len(X_test_pima)} patients "
          f"({y_test_pima.sum()} positive, {(y_test_pima == 0).sum()} negative)")

    # ── Load all models ──────────────────────────────────────────────────
    model_clinical = joblib.load(MODELS_DIR / "diabetes_model.pkl")
    scaler         = joblib.load(MODELS_DIR / "diabetes_scaler.pkl")
    model_brfss    = joblib.load(MODELS_DIR / "brfss_model.pkl")
    model_pima     = joblib.load(MODELS_DIR / "pima_model.pkl")

    meta_model = None
    try:
        meta_model = joblib.load(MODELS_DIR / "stacked_meta_model.pkl")
        print("[OK] Stacked meta-model loaded")
        print(f"     Coefficients: M1={meta_model.coef_[0][0]:+.4f}, "
              f"M2={meta_model.coef_[0][1]:+.4f}, M3={meta_model.coef_[0][2]:+.4f}")
        print(f"     Intercept: {meta_model.intercept_[0]:+.4f}")
    except Exception as e:
        print(f"[WARN] Stacked meta-model not found: {e}")

    # ═══════════════════════════════════════════════════════════════════════
    #  STRESS TEST CONDITION: M1 & M2 degraded, M3 real
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("  PHASE 1: STRESS TEST (Pima held-out, M1 & M2 degraded)")
    print("=" * 90)

    y_true = y_test_pima.values

    # ── Model 3: Pima — REAL features (this is the well-informed model) ──
    prob_m3 = model_pima.predict_proba(X_test_pima)[:, 1]
    pred_m3 = (prob_m3 >= 0.5).astype(int)

    # ── Model 1: Clinical — DEGRADED (only age + bmi from Pima) ──────────
    clinical_rows = [_pima_to_clinical_row(df.iloc[i]) for i in X_test_pima.index]
    clinical_df = pd.DataFrame(clinical_rows, columns=CLINICAL_FEATURES)
    clinical_scaled = scaler.transform(clinical_df)
    prob_m1 = model_clinical.predict_proba(clinical_scaled)[:, 1]

    # ── Model 2: BRFSS — DEGRADED (only age from Pima) ───────────────────
    brfss_rows = [_pima_to_brfss_row(df.iloc[i]) for i in X_test_pima.index]
    brfss_df = pd.DataFrame(brfss_rows, columns=BRFSS_FEATURES)
    prob_m2 = model_brfss.predict_proba(brfss_df)[:, 1]

    # ── Per-model diagnostics ────────────────────────────────────────────
    print("\n--- Per-Model Diagnostics (Stress Test) ---")
    for name, prob in [("M1 Clinical (degraded)", prob_m1),
                       ("M2 BRFSS (degraded)", prob_m2),
                       ("M3 Pima (real)", prob_m3)]:
        pred = (prob >= 0.5).astype(int)
        brier = brier_score_loss(y_true, prob)
        f1 = f1_score(y_true, pred, zero_division=0)
        auc = roc_auc_score(y_true, prob)
        print(f"  {name:30s}  F1={f1:.4f}  AUC={auc:.4f}  Brier={brier:.4f}  "
              f"mean_prob={prob.mean():.4f}  std_prob={prob.std():.4f}")

    # ═══════════════════════════════════════════════════════════════════════
    #  APPROACH A: Fixed-weight rule (baseline)
    # ═══════════════════════════════════════════════════════════════════════
    # No clinical labs present in Pima → use WITHOUT_CLINICAL weights
    prob_fixed = W1_WITHOUT * prob_m1 + W2_WITHOUT * prob_m2 + W3_WITHOUT * prob_m3
    pred_fixed = (prob_fixed >= 0.5).astype(int)

    # ═══════════════════════════════════════════════════════════════════════
    #  APPROACH B: Stacked meta-model
    # ═══════════════════════════════════════════════════════════════════════
    if meta_model is not None:
        meta_input = np.column_stack([prob_m1, prob_m2, prob_m3])
        prob_stacked = meta_model.predict_proba(meta_input)[:, 1]
        pred_stacked = (prob_stacked >= 0.5).astype(int)
    else:
        prob_stacked = prob_fixed.copy()
        pred_stacked = pred_fixed.copy()
        print("[WARN] No stacked model — using fixed-weight as fallback for approach B")

    # ═══════════════════════════════════════════════════════════════════════
    #  APPROACH C: Fixed-weight + recalibration (Platt scaling on M1 & M2)
    # ═══════════════════════════════════════════════════════════════════════
    print("\n--- Calibration: Platt Scaling on M1 & M2 ---")

    # Use Pima TRAINING set (not test set) to fit calibrators
    # Split training into calibration fitting vs. actual training
    X_train_cal, X_cal_val, y_train_cal, y_cal_val = train_test_split(
        X_train_pima, y_train_pima, test_size=0.5, random_state=42, stratify=y_train_pima)

    # Generate M1 & M2 degraded predictions on the calibration validation set
    cal_clinical_rows = [_pima_to_clinical_row(df.iloc[i]) for i in X_cal_val.index]
    cal_clinical_df = pd.DataFrame(cal_clinical_rows, columns=CLINICAL_FEATURES)
    cal_clinical_scaled = scaler.transform(cal_clinical_df)
    cal_prob_m1 = model_clinical.predict_proba(cal_clinical_scaled)[:, 1]

    cal_brfss_rows = [_pima_to_brfss_row(df.iloc[i]) for i in X_cal_val.index]
    cal_brfss_df = pd.DataFrame(cal_brfss_rows, columns=BRFSS_FEATURES)
    cal_prob_m2 = model_brfss.predict_proba(cal_brfss_df)[:, 1]

    cal_y = y_cal_val.values

    # Fit Platt scaling (logistic regression) on M1 raw probs → true labels
    platt_m1 = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    platt_m1.fit(cal_prob_m1.reshape(-1, 1), cal_y)
    print(f"  Platt M1: coef={platt_m1.coef_[0][0]:+.4f}, intercept={platt_m1.intercept_[0]:+.4f}")

    platt_m2 = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    platt_m2.fit(cal_prob_m2.reshape(-1, 1), cal_y)
    print(f"  Platt M2: coef={platt_m2.coef_[0][0]:+.4f}, intercept={platt_m2.intercept_[0]:+.4f}")

    # Apply Platt scaling to TEST set M1 & M2 probabilities
    prob_m1_calibrated = platt_m1.predict_proba(prob_m1.reshape(-1, 1))[:, 1]
    prob_m2_calibrated = platt_m2.predict_proba(prob_m2.reshape(-1, 1))[:, 1]

    prob_recal = W1_WITHOUT * prob_m1_calibrated + W2_WITHOUT * prob_m2_calibrated + W3_WITHOUT * prob_m3
    pred_recal = (prob_recal >= 0.5).astype(int)

    print(f"  M1 raw mean prob:   {prob_m1.mean():.4f} -> calibrated: {prob_m1_calibrated.mean():.4f}")
    print(f"  M2 raw mean prob:   {prob_m2.mean():.4f} -> calibrated: {prob_m2_calibrated.mean():.4f}")

    # ═══════════════════════════════════════════════════════════════════════
    #  APPROACH D: Confidence-weighted ensemble
    # ═══════════════════════════════════════════════════════════════════════
    # In the stress test, M1 gets only 2/9 features (age, bmi), M2 gets 1/14 (age),
    # M3 gets all 13/13
    m1_coverage = 2.0 / 9.0    # age + bmi out of 9 clinical features
    m2_coverage = 1.0 / 14.0   # only age_senior derived from age, rest defaulted
    m3_coverage = 13.0 / 13.0  # all Pima features present

    prob_conf = confidence_weighted_ensemble(
        prob_m1, prob_m2, prob_m3,
        m1_coverage, m2_coverage, m3_coverage)
    pred_conf = (prob_conf >= 0.5).astype(int)

    # ═══════════════════════════════════════════════════════════════════════
    #  STRESS TEST METRICS
    # ═══════════════════════════════════════════════════════════════════════
    stress_results = {
        "a) Fixed-weight (baseline)":       compute_all_metrics(y_true, pred_fixed, prob_fixed),
        "b) Stacked meta-model":            compute_all_metrics(y_true, pred_stacked, prob_stacked),
        "c) Fixed-weight + recalibration":  compute_all_metrics(y_true, pred_recal, prob_recal),
        "d) Confidence-weighted":           compute_all_metrics(y_true, pred_conf, prob_conf),
        "--- M3 Pima solo (reference)":     compute_all_metrics(y_true, pred_m3, prob_m3),
    }
    print_metrics_table(stress_results, "STRESS TEST RESULTS (M1 & M2 degraded)")

    # ═══════════════════════════════════════════════════════════════════════
    #  SAVE PER-PATIENT CSV (Step 2)
    # ═══════════════════════════════════════════════════════════════════════
    csv_df = pd.DataFrame({
        "patient_idx":              X_test_pima.index.values,
        "y_true":                   y_true,
        "prob_m1_degraded":         np.round(prob_m1, 6),
        "prob_m2_degraded":         np.round(prob_m2, 6),
        "prob_m3_real":             np.round(prob_m3, 6),
        "prob_ensemble_fixed":      np.round(prob_fixed, 6),
        "pred_ensemble_fixed":      pred_fixed,
        "prob_stacked":             np.round(prob_stacked, 6),
        "pred_stacked":             pred_stacked,
        "prob_m1_calibrated":       np.round(prob_m1_calibrated, 6),
        "prob_m2_calibrated":       np.round(prob_m2_calibrated, 6),
        "prob_recalibrated":        np.round(prob_recal, 6),
        "pred_recalibrated":        pred_recal,
        "prob_confidence_weighted": np.round(prob_conf, 6),
        "pred_confidence_weighted": pred_conf,
    })

    csv_path = OUTPUT_DIR / "stress_test_per_patient_predictions.csv"
    csv_df.to_csv(csv_path, index=False)
    print(f"\n[OK] Per-patient CSV saved: {csv_path} ({len(csv_df)} rows)")

    # ═══════════════════════════════════════════════════════════════════════
    #  NORMAL-TEST CONDITION: Each model's own proper test set
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("  PHASE 2: NORMAL TEST (each model on its own proper test set)")
    print("=" * 90)

    # --- Load & prepare Model 1's clinical test set ---
    clin_csv = BASE_DIR / "Dataset" / "diabetes_prediction_dataset.csv"
    df_clin = pd.read_csv(clin_csv, encoding="utf-8-sig")
    df_clin = df_clin[df_clin["gender"] != "Other"]
    df_clin = df_clin[df_clin["age"] >= 1]
    df_clin["bmi"] = df_clin["bmi"].clip(lower=10, upper=60)
    df_clin["smoking_unknown"] = (df_clin["smoking_history"] == "No Info").astype(int)
    smoking_risk_map = {"No Info": 0, "never": 0, "not current": 1, "ever": 2, "current": 3, "former": 4}
    df_clin["smoking_risk"] = df_clin["smoking_history"].map(smoking_risk_map)
    df_clin["gender_male"] = (df_clin["gender"] == "Male").astype(int)
    df_clin["age_group"] = pd.cut(df_clin["age"], bins=[0, 18, 30, 45, 60, 80], labels=[0, 1, 2, 3, 4]).astype(int)
    df_clin["bmi_category"] = pd.cut(df_clin["bmi"], bins=[0, 18.5, 25, 30, 60], labels=[0, 1, 2, 3]).astype(int)

    X_clin = df_clin[CLINICAL_FEATURES]
    y_clin = df_clin["diabetes"]
    _, X_test_clin, _, y_test_clin = train_test_split(
        X_clin, y_clin, test_size=0.20, random_state=42, stratify=y_clin)

    # --- Load & prepare Model 2's BRFSS test set ---
    brfss_csv = BASE_DIR / "Dataset" / "diabetes_binary_health_indicators_BRFSS2015.csv"
    df_brfss = pd.read_csv(brfss_csv)
    df_brfss["Diabetes_binary"] = df_brfss["Diabetes_binary"].astype(int)
    df_brfss["multi_risk"] = (df_brfss["HighBP"] + df_brfss["HighChol"] + df_brfss["Stroke"] +
                              df_brfss["HeartDiseaseorAttack"] + df_brfss["DiffWalk"])
    df_brfss["age_senior"] = (df_brfss["Age"] >= 9).astype(int)
    df_brfss["poor_health_days"] = df_brfss["MentHlth"] + df_brfss["PhysHlth"]
    df_brfss["low_income_no_doc"] = ((df_brfss["Income"] <= 3) & (df_brfss["NoDocbcCost"] == 1)).astype(int)

    X_brfss = df_brfss[BRFSS_FEATURES]
    y_brfss = df_brfss["Diabetes_binary"]
    _, X_test_brfss, _, y_test_brfss = train_test_split(
        X_brfss, y_brfss, test_size=0.20, random_state=42, stratify=y_brfss)

    # Now run ensemble on the diabetes_clean.csv corpus (same as evaluate.py's normal test)
    # This is the shared corpus where M1 has real features, but M2 & M3 are approximated
    clean_csv = MODELS_DIR / "diabetes_clean.csv"
    df_clean = pd.read_csv(clean_csv)
    X_clean = df_clean[CLINICAL_FEATURES].values
    y_clean = df_clean["diabetes"].values

    print(f"\nNormal test sizes: Clinical={len(X_test_clin)}, BRFSS={len(X_test_brfss)}, "
          f"Pima={len(X_test_pima)}, Shared corpus={len(df_clean)}")

    # --- Generate predictions on the shared corpus (normal condition) ---
    # M1: clinical features are REAL
    X_clean_scaled = scaler.transform(X_clean)
    norm_prob_m1 = model_clinical.predict_proba(X_clean_scaled)[:, 1]

    # M2: approximated from clinical (same as evaluate.py)
    def _build_brfss_from_clinical(row):
        high_bp = int(row.get("hypertension", 0))
        heart_d = int(row.get("heart_disease", 0))
        age = int(row["age"])
        multi_risk = high_bp + heart_d
        age_senior = 1 if age >= 60 else 0
        return [high_bp, 0, 1, 0, heart_d, 1, 0, 0, 0, 0, multi_risk, age_senior, 0, 0]

    def _build_pima_from_clinical(row):
        glucose = 117.0; bmi = float(row["bmi"]); bp = 72.0; skin = 27.0
        insulin = 79.8; pedigree = 0.1; age = float(row["age"])
        gc = 0 if glucose < 100 else (1 if glucose < 126 else 2)
        bc = 0 if bmi < 18.5 else (1 if bmi < 25 else (2 if bmi < 30 else 3))
        ag = 0 if age < 30 else (1 if age < 45 else (2 if age < 60 else 3))
        return [0, glucose, bp, skin, insulin, bmi, pedigree, age, gc, bc, ag, glucose * bmi, int(pedigree >= 0.527)]

    norm_brfss_rows = [_build_brfss_from_clinical(df_clean.iloc[i]) for i in range(len(df_clean))]
    norm_brfss_df = pd.DataFrame(norm_brfss_rows, columns=BRFSS_FEATURES)
    norm_prob_m2 = model_brfss.predict_proba(norm_brfss_df)[:, 1]

    norm_pima_rows = [_build_pima_from_clinical(df_clean.iloc[i]) for i in range(len(df_clean))]
    norm_pima_df = pd.DataFrame(norm_pima_rows, columns=PIMA_FEATURES)
    norm_prob_m3 = model_pima.predict_proba(norm_pima_df)[:, 1]

    # Approach A: Fixed-weight (without clinical labs in diabetes_clean)
    norm_prob_fixed = W1_WITHOUT * norm_prob_m1 + W2_WITHOUT * norm_prob_m2 + W3_WITHOUT * norm_prob_m3
    norm_pred_fixed = (norm_prob_fixed >= 0.5).astype(int)

    # Approach B: Stacked meta-model
    if meta_model is not None:
        norm_meta_input = np.column_stack([norm_prob_m1, norm_prob_m2, norm_prob_m3])
        norm_prob_stacked = meta_model.predict_proba(norm_meta_input)[:, 1]
    else:
        norm_prob_stacked = norm_prob_fixed.copy()
    norm_pred_stacked = (norm_prob_stacked >= 0.5).astype(int)

    # Approach C: Fixed-weight + recalibration
    # Use the SAME Platt calibrators fitted on Pima calibration data
    # This tests whether the calibration transfers (it may not — that's informative)
    norm_prob_m1_cal = platt_m1.predict_proba(norm_prob_m1.reshape(-1, 1))[:, 1]
    norm_prob_m2_cal = platt_m2.predict_proba(norm_prob_m2.reshape(-1, 1))[:, 1]
    norm_prob_recal = W1_WITHOUT * norm_prob_m1_cal + W2_WITHOUT * norm_prob_m2_cal + W3_WITHOUT * norm_prob_m3
    norm_pred_recal = (norm_prob_recal >= 0.5).astype(int)

    # Approach D: Confidence-weighted
    # On the shared corpus, M1 has all 9/9 features, M2 and M3 are approximated
    # M2 gets hypertension + heart_disease + age → ~3/14
    # M3 gets bmi + age → ~2/13
    norm_m1_cov = 9.0 / 9.0
    norm_m2_cov = 3.0 / 14.0
    norm_m3_cov = 2.0 / 13.0
    norm_prob_conf = confidence_weighted_ensemble(
        norm_prob_m1, norm_prob_m2, norm_prob_m3,
        norm_m1_cov, norm_m2_cov, norm_m3_cov)
    norm_pred_conf = (norm_prob_conf >= 0.5).astype(int)

    # ── Normal-test metrics ──────────────────────────────────────────────
    normal_results = {
        "a) Fixed-weight (baseline)":       compute_all_metrics(y_clean, norm_pred_fixed, norm_prob_fixed),
        "b) Stacked meta-model":            compute_all_metrics(y_clean, norm_pred_stacked, norm_prob_stacked),
        "c) Fixed-weight + recalibration":  compute_all_metrics(y_clean, norm_pred_recal, norm_prob_recal),
        "d) Confidence-weighted":           compute_all_metrics(y_clean, norm_pred_conf, norm_prob_conf),
    }
    print_metrics_table(normal_results, "NORMAL TEST RESULTS (shared corpus, M1 has real features)")

    # Also run individual models on their OWN proper test sets for reference
    print("\n--- Individual Model Performance on Own Test Sets ---")
    # M1 on its own test set
    clin_scaled = scaler.transform(X_test_clin)
    clin_prob = model_clinical.predict_proba(clin_scaled)[:, 1]
    clin_pred = (clin_prob >= 0.5).astype(int)
    clin_metrics = compute_all_metrics(y_test_clin.values, clin_pred, clin_prob)
    print(f"  M1 Clinical (own test): F1={clin_metrics['f1']} AUC={clin_metrics['roc_auc']}")

    # M2 on its own test set
    brfss_prob = model_brfss.predict_proba(X_test_brfss)[:, 1]
    brfss_pred = (brfss_prob >= 0.5).astype(int)
    brfss_metrics = compute_all_metrics(y_test_brfss.values, brfss_pred, brfss_prob)
    print(f"  M2 BRFSS (own test):    F1={brfss_metrics['f1']} AUC={brfss_metrics['roc_auc']}")

    # M3 on its own test set
    pima_prob = model_pima.predict_proba(X_test_pima)[:, 1]
    pima_pred = (pima_prob >= 0.5).astype(int)
    pima_metrics = compute_all_metrics(y_test_pima.values, pima_pred, pima_prob)
    print(f"  M3 Pima (own test):     F1={pima_metrics['f1']} AUC={pima_metrics['roc_auc']}")

    # ═══════════════════════════════════════════════════════════════════════
    #  SAVE FULL BENCHMARK JSON
    # ═══════════════════════════════════════════════════════════════════════
    benchmark = {
        "description": "Ensemble stress test & calibration benchmark",
        "stress_test": {
            "description": "Pima held-out test set (154 patients). M1 & M2 receive only age+bmi, M3 has real features.",
            "n_patients": int(len(y_true)),
            "n_positive": int(y_true.sum()),
            "n_negative": int((y_true == 0).sum()),
            "per_model_diagnostics": {
                "m1_clinical_degraded": {
                    "brier_score": _safe_round(brier_score_loss(y_true, prob_m1)),
                    "f1": _safe_round(f1_score(y_true, (prob_m1 >= 0.5).astype(int), zero_division=0)),
                    "roc_auc": _safe_round(roc_auc_score(y_true, prob_m1)),
                    "mean_prob": _safe_round(prob_m1.mean()),
                    "std_prob": _safe_round(prob_m1.std()),
                },
                "m2_brfss_degraded": {
                    "brier_score": _safe_round(brier_score_loss(y_true, prob_m2)),
                    "f1": _safe_round(f1_score(y_true, (prob_m2 >= 0.5).astype(int), zero_division=0)),
                    "roc_auc": _safe_round(roc_auc_score(y_true, prob_m2)),
                    "mean_prob": _safe_round(prob_m2.mean()),
                    "std_prob": _safe_round(prob_m2.std()),
                },
                "m3_pima_real": {
                    "brier_score": _safe_round(brier_score_loss(y_true, prob_m3)),
                    "f1": _safe_round(f1_score(y_true, pred_m3, zero_division=0)),
                    "roc_auc": _safe_round(roc_auc_score(y_true, prob_m3)),
                    "mean_prob": _safe_round(prob_m3.mean()),
                    "std_prob": _safe_round(prob_m3.std()),
                },
            },
            "calibration": {
                "platt_m1_coef": _safe_round(platt_m1.coef_[0][0]),
                "platt_m1_intercept": _safe_round(platt_m1.intercept_[0]),
                "platt_m2_coef": _safe_round(platt_m2.coef_[0][0]),
                "platt_m2_intercept": _safe_round(platt_m2.intercept_[0]),
                "m1_mean_prob_before": _safe_round(prob_m1.mean()),
                "m1_mean_prob_after": _safe_round(prob_m1_calibrated.mean()),
                "m2_mean_prob_before": _safe_round(prob_m2.mean()),
                "m2_mean_prob_after": _safe_round(prob_m2_calibrated.mean()),
            },
            "results": stress_results,
        },
        "normal_test": {
            "description": "diabetes_clean.csv shared corpus (99k rows). M1 has real clinical features.",
            "n_patients": int(len(y_clean)),
            "results": normal_results,
        },
        "individual_model_own_test": {
            "m1_clinical": clin_metrics,
            "m2_brfss": brfss_metrics,
            "m3_pima": pima_metrics,
        },
        "stacked_meta_model_info": {
            "loaded": meta_model is not None,
            "coefficients": {
                "m1": _safe_round(meta_model.coef_[0][0]) if meta_model else None,
                "m2": _safe_round(meta_model.coef_[0][1]) if meta_model else None,
                "m3": _safe_round(meta_model.coef_[0][2]) if meta_model else None,
            },
            "intercept": _safe_round(meta_model.intercept_[0]) if meta_model else None,
        },
    }

    json_path = OUTPUT_DIR / "stress_test_benchmark.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2, default=str)
    print(f"\n[OK] Benchmark JSON saved: {json_path}")

    # ── Final summary ────────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("  SUMMARY")
    print("=" * 90)
    print(f"\n  Stress-test (degraded M1 & M2, Pima ground truth):")
    print(f"    Fixed-weight F1:       {stress_results['a) Fixed-weight (baseline)']['f1']}")
    print(f"    Stacked meta-model F1: {stress_results['b) Stacked meta-model']['f1']}")
    print(f"    Recalibrated F1:       {stress_results['c) Fixed-weight + recalibration']['f1']}")
    print(f"    Confidence-weighted F1:{stress_results['d) Confidence-weighted']['f1']}")
    print(f"    M3 solo F1 (ref):      {stress_results['--- M3 Pima solo (reference)']['f1']}")

    print(f"\n  Normal-test (shared corpus, M1 real features):")
    print(f"    Fixed-weight F1:       {normal_results['a) Fixed-weight (baseline)']['f1']}")
    print(f"    Stacked meta-model F1: {normal_results['b) Stacked meta-model']['f1']}")
    print(f"    Recalibrated F1:       {normal_results['c) Fixed-weight + recalibration']['f1']}")
    print(f"    Confidence-weighted F1:{normal_results['d) Confidence-weighted']['f1']}")

    print(f"\n  Output files:")
    print(f"    {csv_path}")
    print(f"    {json_path}")
    print("=" * 90)


if __name__ == "__main__":
    main()
