#!/usr/bin/env python3
"""
v3_helpers.py — Shared utility functions for the v3 corrected pipeline.

Contains: metric computation, bootstrap CIs, ECE, threshold tuning,
CDC risk test scoring, feature converters, and figure helpers.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    average_precision_score, accuracy_score, brier_score_loss,
    confusion_matrix, precision_recall_curve,
)
from scipy import stats as sp_stats


# ═══════════════════════════════════════════════════════════════════════════
#  ROUNDING HELPER
# ═══════════════════════════════════════════════════════════════════════════

def safe_round(val, n=4):
    """Round, handling NaN/None gracefully."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    return round(float(val), n)


# ═══════════════════════════════════════════════════════════════════════════
#  EXPECTED CALIBRATION ERROR
# ═══════════════════════════════════════════════════════════════════════════

def compute_ece(y_true, y_prob, n_bins=10):
    """
    Compute Expected Calibration Error (ECE) with equal-width bins.
    Returns ECE as a float in [0, 1].
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (y_prob > lo) & (y_prob <= hi) if lo > 0 else (y_prob >= lo) & (y_prob <= hi)
        n_bin = mask.sum()
        if n_bin == 0:
            continue
        avg_conf = y_prob[mask].mean()
        avg_acc = y_true[mask].mean()
        ece += (n_bin / len(y_true)) * abs(avg_acc - avg_conf)
    return float(ece)


# ═══════════════════════════════════════════════════════════════════════════
#  FULL METRIC SUITE
# ═══════════════════════════════════════════════════════════════════════════

def compute_full_metrics(y_true, y_pred, y_prob):
    """
    Compute the full metric suite:
    F1, precision, recall, specificity, ROC-AUC, average precision,
    accuracy, Brier score, ECE (10 bins).
    Returns a dict.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    try:
        roc = roc_auc_score(y_true, y_prob)
    except ValueError:
        roc = None  # single class

    try:
        ap = average_precision_score(y_true, y_prob)
    except ValueError:
        ap = None

    return {
        "f1":               safe_round(f1_score(y_true, y_pred, zero_division=0)),
        "precision":        safe_round(precision_score(y_true, y_pred, zero_division=0)),
        "recall":           safe_round(recall_score(y_true, y_pred, zero_division=0)),
        "specificity":      safe_round(specificity),
        "roc_auc":          safe_round(roc),
        "avg_precision":    safe_round(ap),
        "accuracy":         safe_round(accuracy_score(y_true, y_pred)),
        "brier_score":      safe_round(brier_score_loss(y_true, y_prob)),
        "ece":              safe_round(compute_ece(y_true, y_prob)),
        "n":                int(len(y_true)),
        "n_positive":       int(y_true.sum()),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }


def compute_metrics_at_threshold(y_true, y_prob, threshold):
    """Compute full metrics at a given threshold."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    metrics = compute_full_metrics(y_true, y_pred, y_prob)
    metrics["threshold"] = safe_round(threshold)
    return metrics


# ═══════════════════════════════════════════════════════════════════════════
#  THRESHOLD TUNING
# ═══════════════════════════════════════════════════════════════════════════

def tune_threshold_f1(y_true, y_prob, n_points=200):
    """Find threshold that maximizes F1 on the given set."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    thresholds = np.linspace(0.01, 0.99, n_points)
    best_f1, best_t = 0.0, 0.5
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        f = f1_score(y_true, pred, zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_t = t
    return float(best_t)


def tune_threshold_sensitivity(y_true, y_prob, target=0.80, n_points=200):
    """Find threshold that achieves ~target sensitivity (recall)."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    thresholds = np.linspace(0.01, 0.99, n_points)
    best_t, best_diff = 0.5, 1.0
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        rec = recall_score(y_true, pred, zero_division=0)
        diff = abs(rec - target)
        if diff < best_diff:
            best_diff = diff
            best_t = t
    return float(best_t)


# ═══════════════════════════════════════════════════════════════════════════
#  BOOTSTRAP CONFIDENCE INTERVALS
# ═══════════════════════════════════════════════════════════════════════════

def _single_metric(y_true, y_pred, y_prob, metric_name):
    """Compute a single named metric."""
    if metric_name == "f1":
        return f1_score(y_true, y_pred, zero_division=0)
    elif metric_name == "precision":
        return precision_score(y_true, y_pred, zero_division=0)
    elif metric_name == "recall":
        return recall_score(y_true, y_pred, zero_division=0)
    elif metric_name == "specificity":
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp = cm[0, 0], cm[0, 1]
        return tn / (tn + fp) if (tn + fp) > 0 else 0.0
    elif metric_name == "roc_auc":
        try:
            return roc_auc_score(y_true, y_prob)
        except ValueError:
            return np.nan
    elif metric_name == "avg_precision":
        try:
            return average_precision_score(y_true, y_prob)
        except ValueError:
            return np.nan
    elif metric_name == "accuracy":
        return accuracy_score(y_true, y_pred)
    elif metric_name == "brier_score":
        return brier_score_loss(y_true, y_prob)
    elif metric_name == "ece":
        return compute_ece(y_true, y_prob)
    return np.nan


METRIC_NAMES = ["f1", "precision", "recall", "specificity", "roc_auc",
                "avg_precision", "accuracy", "brier_score", "ece"]


def bootstrap_all_metrics(y_true, y_pred, y_prob, n_resamples=1000,
                          ci=0.95, random_state=42):
    """
    Bootstrap 95% CIs for all standard metrics.
    Uses stratified resampling to preserve class balance.
    Returns dict[metric_name] -> {"point": ..., "ci_lo": ..., "ci_hi": ..., "ci_width": ...}
    """
    rng = np.random.RandomState(random_state)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)
    n = len(y_true)

    # Indices for stratified bootstrap
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    boot_results = {m: [] for m in METRIC_NAMES}

    for _ in range(n_resamples):
        # Stratified resample
        pos_sample = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        neg_sample = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([pos_sample, neg_sample])

        yt = y_true[idx]
        yp = y_pred[idx]
        ypr = y_prob[idx]

        for m in METRIC_NAMES:
            boot_results[m].append(_single_metric(yt, yp, ypr, m))

    alpha = (1.0 - ci) / 2.0
    result = {}
    for m in METRIC_NAMES:
        vals = np.array(boot_results[m])
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            result[m] = {"point": None, "ci_lo": None, "ci_hi": None, "ci_width": None}
        else:
            point = _single_metric(y_true, y_pred, y_prob, m)
            lo = float(np.percentile(vals, alpha * 100))
            hi = float(np.percentile(vals, (1 - alpha) * 100))
            result[m] = {
                "point": safe_round(point),
                "ci_lo": safe_round(lo),
                "ci_hi": safe_round(hi),
                "ci_width": safe_round(hi - lo),
            }
    return result


def flag_wide_ci(bootstrap_result, threshold_ratio=2.0):
    """Flag metrics where CI width > threshold_ratio × |point estimate|."""
    flags = []
    for m, vals in bootstrap_result.items():
        if vals["point"] is not None and vals["ci_width"] is not None:
            if abs(vals["point"]) > 0 and vals["ci_width"] > threshold_ratio * abs(vals["point"]):
                flags.append(m)
            elif vals["point"] == 0 and vals["ci_width"] > 0.1:
                flags.append(m)
    return flags


# ═══════════════════════════════════════════════════════════════════════════
#  CDC PREDIABETES RISK TEST
# ═══════════════════════════════════════════════════════════════════════════

def cdc_risk_score_brfss(df_raw):
    """
    Approximate the CDC Prediabetes Risk Test from BRFSS fields.

    Mappable items (4 of 7):
      1. Age ≥ 45  → BRFSS 'Age' column (categorical: 7=45-49, 8=50-54, ...)
      2. BMI ≥ 25  → BRFSS 'BMI' column (continuous)
      3. Physically inactive → PhysActivity == 0
      4. Ever told high BP → HighBP == 1

    NOT mappable (documented as omitted):
      5. Parent/sibling with diabetes — no family history in BRFSS
      6. Gestational diabetes — no GDM indicator in BRFSS
      7. Ever told prediabetes — no prediabetes indicator in this dataset version

    Scoring: >= 3 items positive → at risk (mirrors CDC threshold of 5+ on full 7-item)
    We use a lower threshold (3 of 4) since we only have 4 items.
    """
    scores = np.zeros(len(df_raw), dtype=int)
    # Age ≥ 45 (BRFSS Age category 7 = 45-49)
    if "Age" in df_raw.columns:
        scores += (df_raw["Age"] >= 7).astype(int).values
    # BMI ≥ 25
    if "BMI" in df_raw.columns:
        scores += (df_raw["BMI"] >= 25.0).astype(int).values
    # Physically inactive
    if "PhysActivity" in df_raw.columns:
        scores += (df_raw["PhysActivity"] == 0).astype(int).values
    # High BP
    if "HighBP" in df_raw.columns:
        scores += (df_raw["HighBP"] == 1).astype(int).values

    predictions = (scores >= 3).astype(int)
    # Pseudo-probability: score / max_possible
    probabilities = scores / 4.0
    return predictions, probabilities, {
        "items_mapped": ["age>=45", "bmi>=25", "physically_inactive", "high_bp"],
        "items_omitted": ["family_history", "gestational_diabetes", "prediabetes_diagnosis"],
        "threshold": "3 of 4 items",
        "note": "Reduced threshold (3/4 vs CDC's 5/7) to compensate for fewer items",
    }


def cdc_risk_score_pima(df):
    """
    Approximate CDC Prediabetes Risk Test from Pima fields.

    Mappable items (3 of 7):
      1. Age ≥ 45 → Age column
      2. BMI ≥ 25 → BMI column
      3. Family history → DiabetesPedigreeFunction ≥ 0.527 (75th percentile, rough proxy)

    NOT mappable:
      4. Physically inactive — no activity data in Pima
      5. High BP — BloodPressure is a measurement, not a diagnosis flag
      6. Gestational diabetes — dataset is all female but no GDM flag
      7. Prediabetes — no indicator

    Threshold: ≥ 2 of 3 items.
    """
    scores = np.zeros(len(df), dtype=int)
    if "Age" in df.columns:
        scores += (df["Age"] >= 45).astype(int).values
    if "BMI" in df.columns:
        scores += (df["BMI"] >= 25.0).astype(int).values
    if "DiabetesPedigreeFunction" in df.columns:
        scores += (df["DiabetesPedigreeFunction"] >= 0.527).astype(int).values

    predictions = (scores >= 2).astype(int)
    probabilities = scores / 3.0
    return predictions, probabilities, {
        "items_mapped": ["age>=45", "bmi>=25", "family_history_proxy(DPF>=0.527)"],
        "items_omitted": ["physically_inactive", "high_bp_diagnosis", "gestational_diabetes", "prediabetes_diagnosis"],
        "threshold": "2 of 3 items",
        "note": "DPF >= 0.527 used as family history proxy (75th percentile of Pima dataset)",
    }


# ═══════════════════════════════════════════════════════════════════════════
#  FEATURE CONVERTERS  (cross-dataset row builders)
# ═══════════════════════════════════════════════════════════════════════════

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


def pima_to_clinical_row(pima_row):
    """Build M1 clinical features from a Pima row (only age + bmi are real)."""
    age = float(pima_row["Age"])
    bmi = float(pima_row["BMI"])
    hypertension = 0
    heart_disease = 0
    gender_male = 0
    smoking_risk = 0
    smoking_unknown = 1
    if age <= 18:     age_group = 0
    elif age <= 30:   age_group = 1
    elif age <= 45:   age_group = 2
    elif age <= 60:   age_group = 3
    else:             age_group = 4
    if bmi <= 18.5:   bmi_category = 0
    elif bmi <= 25:   bmi_category = 1
    elif bmi <= 30:   bmi_category = 2
    else:             bmi_category = 3
    return [age, bmi, hypertension, heart_disease, gender_male,
            smoking_risk, smoking_unknown, age_group, bmi_category]


def pima_to_brfss_row(pima_row):
    """Build M2 BRFSS features from a Pima row (mostly defaulted)."""
    age = int(pima_row["Age"])
    high_bp = 0
    heart_d = 0
    multi_risk = 0
    age_senior = 1 if age >= 60 else 0
    return [high_bp, 0, 1, 0, heart_d, 1, 0, 0, 0, 0,
            multi_risk, age_senior, 0, 0]


def clinical_to_brfss_row(row):
    """Build M2 BRFSS features from a clinical-dataset row."""
    high_bp = int(row.get("hypertension", 0))
    heart_d = int(row.get("heart_disease", 0))
    age = int(row["age"])
    multi_risk = high_bp + heart_d
    age_senior = 1 if age >= 60 else 0
    return [high_bp, 0, 1, 0, heart_d, 1, 0, 0, 0, 0,
            multi_risk, age_senior, 0, 0]


def clinical_to_pima_row(row):
    """Build M3 Pima features from a clinical-dataset row."""
    glucose = 117.0
    bmi = float(row["bmi"])
    bp = 72.0
    skin_thick = 27.0
    insulin = 79.8
    pedigree = 0.1
    age = float(row["age"])
    gc = 0 if glucose < 100 else (1 if glucose < 126 else 2)
    bc = 0 if bmi < 18.5 else (1 if bmi < 25 else (2 if bmi < 30 else 3))
    ag = 0 if age < 30 else (1 if age < 45 else (2 if age < 60 else 3))
    return [0, glucose, bp, skin_thick, insulin, bmi, pedigree, age,
            gc, bc, ag, glucose * bmi, int(pedigree >= 0.527)]


def brfss_to_clinical_row(row):
    """Build M1 clinical features from a BRFSS row (heavily defaulted)."""
    high_bp = int(row.get("HighBP", 0))
    heart_d = int(row.get("HeartDiseaseorAttack", 0))
    # BRFSS Age is categorical (1-13). Approximate: category * 5 + 20
    age_cat = int(row.get("Age", 5))
    age = age_cat * 5 + 20  # rough mapping
    age = min(max(age, 18), 80)
    bmi = float(row.get("BMI", 28.0)) if "BMI" in row.index else 28.0
    gender_male = int(row.get("Sex", 0))  # BRFSS Sex: 0=female, 1=male
    smoking_risk = 0
    smoking_unknown = 1
    if age <= 18:     age_group = 0
    elif age <= 30:   age_group = 1
    elif age <= 45:   age_group = 2
    elif age <= 60:   age_group = 3
    else:             age_group = 4
    if bmi <= 18.5:   bmi_category = 0
    elif bmi <= 25:   bmi_category = 1
    elif bmi <= 30:   bmi_category = 2
    else:             bmi_category = 3
    return [age, bmi, high_bp, heart_d, gender_male,
            smoking_risk, smoking_unknown, age_group, bmi_category]


def brfss_to_pima_row(row):
    """Build M3 Pima features from a BRFSS row (almost entirely defaulted)."""
    age_cat = int(row.get("Age", 5))
    age = float(age_cat * 5 + 20)
    bmi = float(row.get("BMI", 28.0)) if "BMI" in row.index else 28.0
    glucose = 117.0
    bp = 72.0
    skin_thick = 27.0
    insulin = 79.8
    pedigree = 0.1
    gc = 0 if glucose < 100 else (1 if glucose < 126 else 2)
    bc = 0 if bmi < 18.5 else (1 if bmi < 25 else (2 if bmi < 30 else 3))
    ag = 0 if age < 30 else (1 if age < 45 else (2 if age < 60 else 3))
    return [0, glucose, bp, skin_thick, insulin, bmi, pedigree, age,
            gc, bc, ag, glucose * bmi, int(pedigree >= 0.527)]


# ═══════════════════════════════════════════════════════════════════════════
#  FIELD COVERAGE (for best-informed routing + confidence weighting)
# ═══════════════════════════════════════════════════════════════════════════

# Coverage fractions when cross-predicting:
# Pima-anchored: M3 has all 13/13, M1 gets 2/9 (age, bmi), M2 gets 1/14 (age)
PIMA_ANCHORED_COVERAGE = (2.0 / 9.0, 1.0 / 14.0, 13.0 / 13.0)
# Clinical-anchored: M1 has all 9/9, M2 gets ~3/14, M3 gets ~2/13
CLINICAL_ANCHORED_COVERAGE = (9.0 / 9.0, 3.0 / 14.0, 2.0 / 13.0)
# BRFSS-anchored: M2 has all 14/14, M1 gets ~3/9, M3 gets ~2/13
BRFSS_ANCHORED_COVERAGE = (3.0 / 9.0, 14.0 / 14.0, 2.0 / 13.0)


def best_informed_routing(prob_m1, prob_m2, prob_m3, coverages):
    """
    Best-informed single model routing.
    For each patient, use only the specialist with the highest field coverage.
    """
    cov = np.array(coverages)
    best_idx = np.argmax(cov)
    probs = [prob_m1, prob_m2, prob_m3]
    return probs[best_idx], f"model{best_idx + 1}"


def confidence_weighted_ensemble(prob_m1, prob_m2, prob_m3, coverages):
    """
    Confidence-weighted ensemble: weight = coverage × |prob - 0.5| × 2 + eps.
    Identical to the app.py implementation.
    """
    prob_m1 = np.asarray(prob_m1, dtype=float)
    prob_m2 = np.asarray(prob_m2, dtype=float)
    prob_m3 = np.asarray(prob_m3, dtype=float)

    eps = 0.05
    conf1 = 2.0 * np.abs(prob_m1 - 0.5)
    conf2 = 2.0 * np.abs(prob_m2 - 0.5)
    conf3 = 2.0 * np.abs(prob_m3 - 0.5)

    ew1 = coverages[0] * (conf1 + eps)
    ew2 = coverages[1] * (conf2 + eps)
    ew3 = coverages[2] * (conf3 + eps)

    total = np.maximum(ew1 + ew2 + ew3, 1e-10)
    w1 = ew1 / total
    w2 = ew2 / total
    w3 = ew3 / total

    return w1 * prob_m1 + w2 * prob_m2 + w3 * prob_m3


# ═══════════════════════════════════════════════════════════════════════════
#  SHAP HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def extract_positive_class_shap(shap_values):
    """Normalize SHAP output to 2-D (n_samples, n_features) for the positive class."""
    if isinstance(shap_values, list):
        return np.array(shap_values[1])
    sv = np.array(shap_values)
    if sv.ndim == 3:
        return sv[..., 1]
    return sv


def shap_faithfulness(full_ranking_indices, visible_ranking_indices,
                      full_mean_abs_shap, visible_mean_abs_shap):
    """
    Compute SHAP faithfulness metrics:
    1. Spearman rank correlation between full and visible rankings
    2. Fraction of top feature's mean|SHAP| carried by first visible feature

    Parameters
    ----------
    full_ranking_indices : list of int
        Feature indices sorted by mean|SHAP| descending (full internal ranking)
    visible_ranking_indices : list of int
        Feature indices sorted by mean|SHAP| descending after exclusion set removed
    full_mean_abs_shap : array
        mean|SHAP| for each feature (full set)
    visible_mean_abs_shap : array
        mean|SHAP| for each visible feature

    Returns
    -------
    dict with spearman_rho, spearman_p, top_visible_fraction
    """
    # Find overlap features for rank correlation
    full_set = set(full_ranking_indices)
    visible_set = set(visible_ranking_indices)
    overlap = full_set & visible_set

    if len(overlap) < 3:
        return {
            "spearman_rho": None,
            "spearman_p": None,
            "top_visible_fraction": None,
            "note": "Too few overlapping features for rank correlation",
        }

    # Rank of each overlapping feature in full and visible rankings
    full_ranks = {f: rank for rank, f in enumerate(full_ranking_indices)}
    vis_ranks = {f: rank for rank, f in enumerate(visible_ranking_indices)}

    overlap_list = sorted(overlap)
    full_r = [full_ranks[f] for f in overlap_list]
    vis_r = [vis_ranks[f] for f in overlap_list]

    rho, p = sp_stats.spearmanr(full_r, vis_r)

    # Fraction: top visible feature's |SHAP| / top full feature's |SHAP|
    top_full_shap = full_mean_abs_shap[full_ranking_indices[0]] if len(full_ranking_indices) > 0 else 0
    top_vis_shap = visible_mean_abs_shap[0] if len(visible_mean_abs_shap) > 0 else 0
    fraction = top_vis_shap / top_full_shap if top_full_shap > 0 else None

    return {
        "spearman_rho": safe_round(rho),
        "spearman_p": safe_round(p),
        "top_visible_fraction": safe_round(fraction) if fraction is not None else None,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  DATA HYGIENE HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def age_band_report(df, age_col="age"):
    """Report count and prevalence by age band."""
    bands = [
        ("< 18", df[age_col] < 18),
        ("18-30", (df[age_col] >= 18) & (df[age_col] < 30)),
        ("30-45", (df[age_col] >= 30) & (df[age_col] < 45)),
        ("45-60", (df[age_col] >= 45) & (df[age_col] < 60)),
        ("60-80", (df[age_col] >= 60) & (df[age_col] <= 80)),
        ("> 80", df[age_col] > 80),
    ]
    report = {}
    total = len(df)
    for label, mask in bands:
        n = int(mask.sum())
        report[label] = {
            "count": n,
            "prevalence_pct": safe_round(100.0 * n / total if total > 0 else 0, 2),
        }
    return report


def find_exact_duplicates(df):
    """Find exact duplicate rows."""
    dupes = df.duplicated(keep=False)
    n_dupes = dupes.sum()
    n_unique_duped = df[dupes].drop_duplicates().shape[0]
    return {
        "total_duplicate_rows": int(n_dupes),
        "unique_duplicated_patterns": int(n_unique_duped),
        "prevalence_pct": safe_round(100.0 * n_dupes / len(df), 2),
    }


def check_single_feature_separability(X, y, feature_names):
    """Check if any single feature perfectly separates the classes."""
    separable = []
    for i, fname in enumerate(feature_names):
        vals = X.iloc[:, i] if hasattr(X, 'iloc') else X[:, i]
        try:
            auc = roc_auc_score(y, vals)
        except ValueError:
            auc = 0.5
        if auc > 0.99 or auc < 0.01:
            separable.append({
                "feature": fname,
                "roc_auc": safe_round(auc),
                "note": "Near-perfect separability — possible leakage",
            })
    return separable


# ═══════════════════════════════════════════════════════════════════════════
#  FIGURE HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def setup_publication_style():
    """Set matplotlib defaults for publication-quality, greyscale-safe figures."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 10,
        "font.family": "serif",
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.figsize": (8, 6),
        "axes.grid": True,
        "grid.alpha": 0.3,
        "lines.linewidth": 1.5,
    })

# Greyscale-safe color palette (distinguishable in B&W via markers/linestyles)
PUB_COLORS = ["#000000", "#555555", "#999999"]
PUB_LINESTYLES = ["-", "--", ":"]
PUB_MARKERS = ["o", "s", "^"]

# For 7-combiner plots
COMBINER_STYLES = {
    "Fixed-weight (0.40/0.35/0.25)":       {"color": "#000000", "ls": "-",  "marker": "o"},
    "Stacked meta-model":                    {"color": "#333333", "ls": "--", "marker": "s"},
    "Fixed-weight + Platt-recalibrated":     {"color": "#555555", "ls": "-.", "marker": "^"},
    "Confidence-weighted":                   {"color": "#777777", "ls": ":",  "marker": "D"},
    "Best-informed routing":                 {"color": "#999999", "ls": "-",  "marker": "v"},
    "Uniform average (1/3)":                 {"color": "#AAAAAA", "ls": "--", "marker": "x"},
    "Best single specialist":                {"color": "#CCCCCC", "ls": ":",  "marker": "+"},
}
