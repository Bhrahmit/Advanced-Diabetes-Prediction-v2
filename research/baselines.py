#!/usr/bin/env python3
"""
baselines.py — Partial FINDRISC and ADA risk score calculators.

These provide non-ML baseline comparisons for the ensemble.
They use only the features available from user input (no lab values required).
"""

import numpy as np
import pandas as pd


def findrisc_partial(age, bmi, waist_approx=None, phys_activity=1,
                     fruits_veggies=0, hypertension=0, high_glucose_history=0,
                     family_diabetes=0):
    """
    Partial Finnish Diabetes Risk Score (FINDRISC).

    We can only approximate because the original FINDRISC uses waist
    circumference (not collected) and medication history. We substitute
    BMI-based waist approximation.

    Returns integer score 0–20 (higher = higher risk).
    Threshold ≥ 12 → "high risk" per FINDRISC guidelines.
    """
    score = 0

    # 1. Age
    if age < 45:
        score += 0
    elif age < 55:
        score += 2
    elif age < 65:
        score += 3
    else:
        score += 4

    # 2. BMI
    if bmi < 25:
        score += 0
    elif bmi < 30:
        score += 1
    else:
        score += 3

    # 3. Waist circumference (approximated from BMI if not given)
    # Using rough BMI-to-waist correlation; this is an approximation
    if waist_approx is not None:
        waist = waist_approx
    else:
        # Rough midpoint: waist ≈ 2.5 * BMI (very approximate)
        waist = 2.5 * bmi

    if waist < 94:      # male threshold; simplified (no gender split)
        score += 0
    elif waist < 102:
        score += 3
    else:
        score += 4

    # 4. Physical activity (≥30 min/day)
    if phys_activity:
        score += 0
    else:
        score += 2

    # 5. Daily consumption of fruits/vegetables
    if fruits_veggies:
        score += 0
    else:
        score += 1

    # 6. Blood pressure medication (use hypertension as proxy)
    if hypertension:
        score += 2

    # 7. History of high blood glucose
    if high_glucose_history:
        score += 5

    # 8. Family history of diabetes
    if family_diabetes:
        score += 5  # first-degree relative

    return min(score, 26)  # theoretical max


def findrisc_predict_from_clinical_row(row):
    """Apply partial FINDRISC to a clinical dataset row.
    Returns (score, binary_prediction at threshold 12)."""
    age = float(row.get("age", 30))
    bmi = float(row.get("bmi", 25))
    hyp = int(row.get("hypertension", 0))

    score = findrisc_partial(
        age=age, bmi=bmi, hypertension=hyp,
        phys_activity=1,  # default: active (conservative)
        fruits_veggies=0,
        family_diabetes=0,
    )
    return score, int(score >= 12)


def findrisc_predict_array(df):
    """Vectorized FINDRISC on a DataFrame with clinical columns.
    Returns (scores, predictions) arrays."""
    scores = np.zeros(len(df))
    for i, (_, row) in enumerate(df.iterrows()):
        scores[i], _ = findrisc_predict_from_clinical_row(row)
    predictions = (scores >= 12).astype(int)
    # Convert score to pseudo-probability [0, 1]
    probabilities = np.clip(scores / 26.0, 0, 1)
    return probabilities, predictions


# ═══════════════════════════════════════════════════════════════════════════
#  ADA Risk Test (simplified)
# ═══════════════════════════════════════════════════════════════════════════

def ada_risk_test(age, bmi, hypertension=0, phys_activity=1,
                  family_diabetes=0, gender_male=0):
    """
    Simplified ADA (American Diabetes Association) Type 2 Diabetes Risk Test.

    The original is a 7-question paper test. We approximate using available fields.
    Returns integer score 0–10. Threshold ≥ 5 → "high risk".
    """
    score = 0

    # 1. Age
    if age >= 60:
        score += 3
    elif age >= 50:
        score += 2
    elif age >= 40:
        score += 1

    # 2. Gender (male = slightly higher risk)
    # Original ADA asks about gestational diabetes (women) — we skip that
    if gender_male:
        score += 1

    # 3. Family history
    if family_diabetes:
        score += 1

    # 4. Hypertension
    if hypertension:
        score += 1

    # 5. Physical activity
    if not phys_activity:
        score += 1

    # 6. BMI-based weight category
    if bmi >= 40:
        score += 3
    elif bmi >= 30:
        score += 2
    elif bmi >= 25:
        score += 1

    return score


def ada_predict_from_clinical_row(row):
    """Apply ADA risk test to a clinical dataset row."""
    age = float(row.get("age", 30))
    bmi = float(row.get("bmi", 25))
    hyp = int(row.get("hypertension", 0))
    gender_male = int(row.get("gender_male", 0))

    score = ada_risk_test(
        age=age, bmi=bmi, hypertension=hyp,
        phys_activity=1,
        family_diabetes=0,
        gender_male=gender_male,
    )
    return score, int(score >= 5)


def ada_predict_array(df):
    """Vectorized ADA risk test on a DataFrame.
    Returns (probabilities, predictions) arrays."""
    scores = np.zeros(len(df))
    for i, (_, row) in enumerate(df.iterrows()):
        scores[i], _ = ada_predict_from_clinical_row(row)
    predictions = (scores >= 5).astype(int)
    probabilities = np.clip(scores / 10.0, 0, 1)
    return probabilities, predictions


if __name__ == "__main__":
    # Quick test
    score_f, pred_f = findrisc_predict_from_clinical_row(
        {"age": 55, "bmi": 32, "hypertension": 1}
    )
    print(f"FINDRISC: score={score_f}, pred={pred_f}")

    score_a, pred_a = ada_predict_from_clinical_row(
        {"age": 55, "bmi": 32, "hypertension": 1, "gender_male": 1}
    )
    print(f"ADA: score={score_a}, pred={pred_a}")
