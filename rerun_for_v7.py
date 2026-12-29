#!/usr/bin/env python3
"""
rerun_for_v7.py — Reproduce Tables VI and VIII for the diabetes ensemble paper.

Experiments:
  A — All-partial coverage sweep (mask each supplied raw field at 25/50/75% and re-derive)
  B — Stratified percentile bootstrap CI computation (B=2000) for Table VI
  verify — Unmasked baseline evaluation across all rules (point estimates)

Usage:
  python rerun_for_v7.py --only verify --cohort pima
  python rerun_for_v7.py --only a --cohort pima --seeds 10
  python rerun_for_v7.py --only b --cohort pima
  python rerun_for_v7.py --only b --cohort clinical
  python rerun_for_v7.py --only b --cohort brfss
"""

import argparse
import json
import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from research.cohorts import (
    load_clinical, load_brfss, load_pima,
    CLINICAL_FEATURES, BRFSS_FEATURES, PIMA_FEATURES,
    PIMA_CONTINUOUS, PIMA_PASSTHROUGH,
    BRFSS_CONTINUOUS, BRFSS_PASSTHROUGH,
    PIMA_DEFAULTS,
)
from research.multiseed import (
    train_clinical_model, train_brfss_model, train_pima_model,
)

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  ADAPT BLOCK — wired to this codebase                             ║
# ║  Fill in: REQUIRED_FIELDS, DEFAULTS, load_cohort,                 ║
# ║           train_specialists, predict_one                           ║
# ╚══════════════════════════════════════════════════════════════════════╝

# --------------------------------------------------------------------------
# REQUIRED_FIELDS — the exact field lists used as |F_k| denominators in the
# production coverage code (app/main.py lines 83-90, _M1/M2/M3_TOTAL_FIELDS).
#
# These must match the production code exactly.  The comments next to
# _M1_TOTAL_FIELDS = 9, _M2_TOTAL_FIELDS = 14, _M3_TOTAL_FIELDS = 13
# enumerate every field.
# --------------------------------------------------------------------------
REQUIRED_FIELDS = {
    "M1": [
        # _M1_TOTAL_FIELDS = 9
        "age", "bmi", "hypertension", "heart_disease",
        "gender_male", "smoking_risk", "smoking_unknown",
        "age_group", "bmi_category",
    ],
    "M2": [
        # _M2_TOTAL_FIELDS = 14
        "HighBP", "HighChol", "CholCheck", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits",
        "Veggies", "HvyAlcoholConsump", "DiffWalk",
        "multi_risk", "age_senior", "poor_health_days", "low_income_no_doc",
    ],
    "M3": [
        # _M3_TOTAL_FIELDS = 13
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
        "BMI", "DiabetesPedigreeFunction", "Age",
        "glucose_category", "bmi_category", "age_group",
        "glucose_bmi_interaction", "high_pedigree",
    ],
}

# --------------------------------------------------------------------------
# DEFAULTS — copied from the serving layer's default map (app/main.py
# engineer_features_*, schemas.py defaults, and research/cohorts.py
# PIMA_DEFAULTS).  These are used when a field is not supplied, to fill
# the gap before feature engineering.
# --------------------------------------------------------------------------
DEFAULTS = {
    "M1": {
        # From app/main.py engineer_features() and schemas.py
        "hypertension": 0,
        "heart_disease": 0,
        "gender_male": 0,           # Female default
        "smoking_risk": 0,          # "no info" → 0
        "smoking_unknown": 1,       # "no info" → unknown=1
        "age_group": None,          # derived from age (always present)
        "bmi_category": None,       # derived from bmi (always present)
    },
    "M2": {
        # From app/main.py engineer_features_brfss() and schemas.py
        "HighBP": 0,
        "HighChol": 0,
        "CholCheck": 1,            # default: checked
        "Stroke": 0,
        "HeartDiseaseorAttack": 0,
        "PhysActivity": 1,          # default: active
        "Fruits": 0,
        "Veggies": 0,
        "HvyAlcoholConsump": 0,
        "DiffWalk": 0,
        "multi_risk": 0,           # derived: sum of risk flags
        "age_senior": None,         # derived from age
        "poor_health_days": 0,
        "low_income_no_doc": 0,
    },
    "M3": {
        # From app/main.py engineer_features_pima() and cohorts.py PIMA_DEFAULTS
        "Pregnancies": 0,
        "Glucose": 117.0,           # dataset median after zero-imputation
        "BloodPressure": 72.0,      # dataset median
        "SkinThickness": 27.0,      # dataset median
        "Insulin": 79.8,            # dataset median
        "BMI": None,                # should always be present
        "DiabetesPedigreeFunction": 0.1,  # baseline (no family history)
        "Age": None,                # should always be present
        "glucose_category": None,   # derived
        "bmi_category": None,       # derived
        "age_group": None,          # derived
        "glucose_bmi_interaction": None,  # derived
        "high_pedigree": None,      # derived
    },
}


def load_cohort(cohort, seed):
    """
    Load a cohort and return (records, labels).

    records: list of dicts mapping RAW supplied field names → values.
             Absent fields = key missing entirely.  This is critical:
             coverage is computed from what is *supplied*, so if we
             pre-fill defaults here, every c_k becomes 1.0.

    labels:  numpy array of 0/1 ground truth.

    We return test-split records only (train split is used internally
    by train_specialists).
    """
    if cohort == "pima":
        _, X_test, _, y_test, df = load_pima(random_state=seed)
        records = []
        for idx in X_test.index:
            row = df.loc[idx]
            rec = {}
            # Raw Pima fields — all 8 original columns are "supplied"
            rec["Pregnancies"] = float(row["Pregnancies"])
            rec["Glucose"] = float(row["Glucose"])
            rec["BloodPressure"] = float(row["BloodPressure"])
            rec["SkinThickness"] = float(row["SkinThickness"])
            rec["Insulin"] = float(row["Insulin"])
            rec["BMI"] = float(row["BMI"])
            rec["DiabetesPedigreeFunction"] = float(row["DiabetesPedigreeFunction"])
            rec["Age"] = float(row["Age"])
            # Derived features that are always computable from the above
            rec["glucose_category"] = int(row["glucose_category"])
            rec["bmi_category"] = int(row["bmi_category"])
            rec["age_group"] = int(row["age_group"])
            rec["glucose_bmi_interaction"] = float(row["glucose_bmi_interaction"])
            rec["high_pedigree"] = int(row["high_pedigree"])
            # Map Pima → M1 raw fields that CAN be derived
            # age and bmi are always present in Pima
            rec["age"] = float(row["Age"])
            rec["bmi"] = float(row["BMI"])
            # M1 derived features computable from age/bmi
            # age_group for M1 uses different bins than Pima
            age = float(row["Age"])
            bmi = float(row["BMI"])
            if age <= 18:
                rec["m1_age_group"] = 0
            elif age <= 30:
                rec["m1_age_group"] = 1
            elif age <= 45:
                rec["m1_age_group"] = 2
            elif age <= 60:
                rec["m1_age_group"] = 3
            else:
                rec["m1_age_group"] = 4
            if bmi <= 18.5:
                rec["m1_bmi_category"] = 0
            elif bmi <= 25:
                rec["m1_bmi_category"] = 1
            elif bmi <= 30:
                rec["m1_bmi_category"] = 2
            else:
                rec["m1_bmi_category"] = 3
            # M2 derived features computable from Pima data
            rec["age_senior"] = 1 if age >= 60 else 0
            # Note: hypertension, heart_disease, gender, smoking are NOT in Pima
            # → those keys are simply absent from the dict
            # Note: HighBP, HighChol, etc. are NOT in Pima → absent
            records.append(rec)
        return records, y_test.values

    elif cohort == "clinical":
        _, X_test, _, y_test, df = load_clinical(random_state=seed)
        records = []
        for idx in X_test.index:
            row = df.loc[idx]
            rec = {}
            # Laboratory indicators for evaluating A(q)
            if "HbA1c_level" in row and pd.notna(row["HbA1c_level"]):
                rec["HbA1c_level"] = float(row["HbA1c_level"])
            if "blood_glucose_level" in row and pd.notna(row["blood_glucose_level"]):
                rec["blood_glucose_level"] = float(row["blood_glucose_level"])
            # M1 features: all 9 are present in clinical dataset
            rec["age"] = float(row["age"])
            rec["bmi"] = float(row["bmi"])
            rec["hypertension"] = int(row["hypertension"])
            rec["heart_disease"] = int(row["heart_disease"])
            rec["gender_male"] = int(row["gender_male"])
            rec["smoking_risk"] = int(row["smoking_risk"])
            rec["smoking_unknown"] = int(row["smoking_unknown"])
            rec["age_group"] = int(row["age_group"])
            rec["bmi_category"] = int(row["bmi_category"])
            # M2: some BRFSS fields can be approximated from clinical
            # hypertension → HighBP, heart_disease → HeartDiseaseorAttack
            rec["HighBP"] = int(row["hypertension"])
            rec["HeartDiseaseorAttack"] = int(row["heart_disease"])
            # Derived M2 fields computable from clinical
            rec["multi_risk"] = int(row["hypertension"]) + int(row["heart_disease"])
            rec["age_senior"] = 1 if float(row["age"]) >= 60 else 0
            # M3: only age and bmi are available from clinical for Pima
            rec["Age"] = float(row["age"])
            rec["BMI"] = float(row["bmi"])
            # Pima derived features from age/bmi
            age = float(row["age"])
            bmi = float(row["bmi"])
            # Pima age_group (different bins)
            if age < 30:
                rec["pima_age_group"] = 0
            elif age < 45:
                rec["pima_age_group"] = 1
            elif age < 60:
                rec["pima_age_group"] = 2
            else:
                rec["pima_age_group"] = 3
            # Pima bmi_category
            if bmi < 18.5:
                rec["pima_bmi_category"] = 0
            elif bmi < 25:
                rec["pima_bmi_category"] = 1
            elif bmi < 30:
                rec["pima_bmi_category"] = 2
            else:
                rec["pima_bmi_category"] = 3
            rec["high_pedigree"] = 0  # no pedigree info → default baseline < 0.527
            # Note: Glucose, BloodPressure, Insulin, etc. NOT in clinical → absent
            # Note: HighChol, CholCheck, Stroke, etc. NOT in clinical → absent
            records.append(rec)
        return records, y_test.values

    elif cohort == "brfss":
        _, X_test, _, y_test, df = load_brfss(random_state=seed)
        records = []
        for idx in X_test.index:
            row = df.loc[idx]
            rec = {}
            # M2 features: all 14 are present in BRFSS dataset
            rec["HighBP"] = int(row["HighBP"])
            rec["HighChol"] = int(row["HighChol"])
            rec["CholCheck"] = int(row["CholCheck"])
            rec["Stroke"] = int(row["Stroke"])
            rec["HeartDiseaseorAttack"] = int(row["HeartDiseaseorAttack"])
            rec["PhysActivity"] = int(row["PhysActivity"])
            rec["Fruits"] = int(row["Fruits"])
            rec["Veggies"] = int(row["Veggies"])
            rec["HvyAlcoholConsump"] = int(row["HvyAlcoholConsump"])
            rec["DiffWalk"] = int(row["DiffWalk"])
            rec["multi_risk"] = int(row["multi_risk"])
            rec["age_senior"] = int(row["age_senior"])
            rec["poor_health_days"] = int(row["poor_health_days"])
            rec["low_income_no_doc"] = int(row["low_income_no_doc"])
            # M1: some fields derivable from BRFSS
            rec["hypertension"] = int(row["HighBP"])
            rec["heart_disease"] = int(row["HeartDiseaseorAttack"])
            # BRFSS has BMI and Age columns
            rec["bmi"] = float(row["BMI"])
            rec["BMI"] = float(row["BMI"])
            # BRFSS Age is categorical (1-13 scale), not raw years
            # Age category 9 ≈ 60-64 years in BRFSS coding
            # We approximate raw age as: age_cat * 5 + 20 (rough midpoint)
            brfss_age_cat = int(row["Age"])
            approx_age = brfss_age_cat * 5 + 20
            rec["age"] = float(approx_age)
            rec["Age"] = float(approx_age)
            # M1 derived from age/bmi
            age = approx_age
            bmi = float(row["BMI"])
            if age <= 18:
                rec["m1_age_group"] = 0
            elif age <= 30:
                rec["m1_age_group"] = 1
            elif age <= 45:
                rec["m1_age_group"] = 2
            elif age <= 60:
                rec["m1_age_group"] = 3
            else:
                rec["m1_age_group"] = 4
            if bmi <= 18.5:
                rec["m1_bmi_category"] = 0
            elif bmi <= 25:
                rec["m1_bmi_category"] = 1
            elif bmi <= 30:
                rec["m1_bmi_category"] = 2
            else:
                rec["m1_bmi_category"] = 3
            # Pima derived from age/bmi
            if age < 30:
                rec["pima_age_group"] = 0
            elif age < 45:
                rec["pima_age_group"] = 1
            elif age < 60:
                rec["pima_age_group"] = 2
            else:
                rec["pima_age_group"] = 3
            if bmi < 18.5:
                rec["pima_bmi_category"] = 0
            elif bmi < 25:
                rec["pima_bmi_category"] = 1
            elif bmi < 30:
                rec["pima_bmi_category"] = 2
            else:
                rec["pima_bmi_category"] = 3
            rec["high_pedigree"] = 0  # no pedigree info in BRFSS
            # Note: gender_male, smoking_risk, smoking_unknown NOT in BRFSS → absent
            # Note: Glucose, BloodPressure, Insulin, etc. NOT in BRFSS → absent
            records.append(rec)
        return records, y_test.values

    else:
        raise ValueError(f"Unknown cohort: {cohort}")


def train_specialists(seed):
    """
    Retrain all three specialist models from scratch with the given seed.
    Returns dict: {"M1": (model, scaler), "M2": pipeline, "M3": pipeline}
    """
    X_tr_clin, _, y_tr_clin, _, _ = load_clinical(random_state=seed)
    X_tr_brfss, _, y_tr_brfss, _, _ = load_brfss(random_state=seed)
    X_tr_pima, _, y_tr_pima, _, _ = load_pima(random_state=seed)

    m1_model, m1_scaler = train_clinical_model(X_tr_clin, y_tr_clin)
    m2_model = train_brfss_model(X_tr_brfss, y_tr_brfss)
    m3_model = train_pima_model(X_tr_pima, y_tr_pima)

    return {
        "M1": (m1_model, m1_scaler),
        "M2": m2_model,
        "M3": m3_model,
    }


def predict_one(rec, models):
    """
    Run inference through all 3 models for a single record.

    rec:    dict of raw supplied fields (may have missing keys)
    models: dict from train_specialists()

    Returns (prob_m1, prob_m2, prob_m3) — per-model P(diabetes).

    Feature engineering mirrors app/main.py exactly:
      - M1: engineer_features() logic
      - M2: engineer_features_brfss() logic
      - M3: engineer_features_pima() logic
    Defaults are applied here (after coverage is computed externally).
    """
    m1_model, m1_scaler = models["M1"]
    m2_model = models["M2"]
    m3_model = models["M3"]

    # ── M1: Clinical features ─────────────────────────────────────────
    age = rec.get("age", 30.0)
    bmi = rec.get("bmi", 25.0)
    hypertension = rec.get("hypertension", DEFAULTS["M1"]["hypertension"])
    heart_disease = rec.get("heart_disease", DEFAULTS["M1"]["heart_disease"])
    gender_male = rec.get("gender_male", DEFAULTS["M1"]["gender_male"])
    smoking_risk = rec.get("smoking_risk", DEFAULTS["M1"]["smoking_risk"])
    smoking_unknown = rec.get("smoking_unknown", DEFAULTS["M1"]["smoking_unknown"])

    # age_group: M1 uses bins [0,18,30,45,60,80] → labels [0,1,2,3,4]
    if "m1_age_group" in rec:
        m1_age_group = rec["m1_age_group"]
    elif "age_group" in rec and "Glucose" not in rec:
        # Clinical-native record, age_group already matches M1
        m1_age_group = rec["age_group"]
    else:
        # Derive from age
        if age <= 18:
            m1_age_group = 0
        elif age <= 30:
            m1_age_group = 1
        elif age <= 45:
            m1_age_group = 2
        elif age <= 60:
            m1_age_group = 3
        else:
            m1_age_group = 4

    # bmi_category: M1 uses bins [0,18.5,25,30,60]
    if "m1_bmi_category" in rec:
        m1_bmi_cat = rec["m1_bmi_category"]
    elif "bmi_category" in rec and "Glucose" not in rec:
        m1_bmi_cat = rec["bmi_category"]
    else:
        if bmi <= 18.5:
            m1_bmi_cat = 0
        elif bmi <= 25:
            m1_bmi_cat = 1
        elif bmi <= 30:
            m1_bmi_cat = 2
        else:
            m1_bmi_cat = 3

    m1_row = pd.DataFrame([{
        "age": age,
        "bmi": bmi,
        "hypertension": int(hypertension),
        "heart_disease": int(heart_disease),
        "gender_male": int(gender_male),
        "smoking_risk": int(smoking_risk),
        "smoking_unknown": int(smoking_unknown),
        "age_group": int(m1_age_group),
        "bmi_category": int(m1_bmi_cat),
    }])[CLINICAL_FEATURES]

    m1_scaled = m1_scaler.transform(m1_row)
    prob_m1 = float(m1_model.predict_proba(m1_scaled)[0][1])

    # ── M2: BRFSS features ───────────────────────────────────────────
    high_bp = int(rec.get("HighBP", DEFAULTS["M2"]["HighBP"]))
    high_chol = int(rec.get("HighChol", DEFAULTS["M2"]["HighChol"]))
    chol_check = int(rec.get("CholCheck", DEFAULTS["M2"]["CholCheck"]))
    stroke = int(rec.get("Stroke", DEFAULTS["M2"]["Stroke"]))
    heart_attack = int(rec.get("HeartDiseaseorAttack",
                               DEFAULTS["M2"]["HeartDiseaseorAttack"]))
    phys_activity = int(rec.get("PhysActivity", DEFAULTS["M2"]["PhysActivity"]))
    fruits = int(rec.get("Fruits", DEFAULTS["M2"]["Fruits"]))
    veggies = int(rec.get("Veggies", DEFAULTS["M2"]["Veggies"]))
    hvy_alcohol = int(rec.get("HvyAlcoholConsump",
                              DEFAULTS["M2"]["HvyAlcoholConsump"]))
    diff_walk = int(rec.get("DiffWalk", DEFAULTS["M2"]["DiffWalk"]))

    # Derived M2 features
    if "multi_risk" in rec:
        multi_risk = int(rec["multi_risk"])
    else:
        multi_risk = high_bp + high_chol + stroke + heart_attack + diff_walk

    if "age_senior" in rec:
        age_senior = int(rec["age_senior"])
    else:
        age_senior = 1 if age >= 60 else 0

    poor_health_days = int(rec.get("poor_health_days",
                                    DEFAULTS["M2"]["poor_health_days"]))
    low_income_no_doc = int(rec.get("low_income_no_doc",
                                     DEFAULTS["M2"]["low_income_no_doc"]))

    m2_row = pd.DataFrame([{
        "HighBP": high_bp,
        "HighChol": high_chol,
        "CholCheck": chol_check,
        "Stroke": stroke,
        "HeartDiseaseorAttack": heart_attack,
        "PhysActivity": phys_activity,
        "Fruits": fruits,
        "Veggies": veggies,
        "HvyAlcoholConsump": hvy_alcohol,
        "DiffWalk": diff_walk,
        "multi_risk": multi_risk,
        "age_senior": age_senior,
        "poor_health_days": poor_health_days,
        "low_income_no_doc": low_income_no_doc,
    }])[BRFSS_FEATURES]

    prob_m2 = float(m2_model.predict_proba(m2_row)[0][1])

    # ── M3: Pima features ────────────────────────────────────────────
    pregnancies = float(rec.get("Pregnancies", DEFAULTS["M3"]["Pregnancies"]))
    glucose = float(rec.get("Glucose", DEFAULTS["M3"]["Glucose"]))
    bp = float(rec.get("BloodPressure", DEFAULTS["M3"]["BloodPressure"]))
    skin = float(rec.get("SkinThickness", DEFAULTS["M3"]["SkinThickness"]))
    insulin = float(rec.get("Insulin", DEFAULTS["M3"]["Insulin"]))
    pima_bmi = float(rec.get("BMI", rec.get("bmi", 25.0)))
    pedigree = float(rec.get("DiabetesPedigreeFunction",
                              DEFAULTS["M3"]["DiabetesPedigreeFunction"]))
    pima_age = float(rec.get("Age", rec.get("age", 30.0)))

    # Derived Pima features — mirror train_pima.py / app/main.py exactly
    if "glucose_category" in rec:
        glucose_cat = int(rec["glucose_category"])
    else:
        if glucose < 100:
            glucose_cat = 0
        elif glucose < 126:
            glucose_cat = 1
        else:
            glucose_cat = 2

    if "pima_bmi_category" in rec:
        pima_bmi_cat = int(rec["pima_bmi_category"])
    elif "bmi_category" in rec and "Glucose" in rec:
        # Pima-native record
        pima_bmi_cat = int(rec["bmi_category"])
    else:
        if pima_bmi < 18.5:
            pima_bmi_cat = 0
        elif pima_bmi < 25:
            pima_bmi_cat = 1
        elif pima_bmi < 30:
            pima_bmi_cat = 2
        else:
            pima_bmi_cat = 3

    if "pima_age_group" in rec:
        pima_age_grp = int(rec["pima_age_group"])
    elif "age_group" in rec and "Glucose" in rec:
        pima_age_grp = int(rec["age_group"])
    else:
        if pima_age < 30:
            pima_age_grp = 0
        elif pima_age < 45:
            pima_age_grp = 1
        elif pima_age < 60:
            pima_age_grp = 2
        else:
            pima_age_grp = 3

    if "glucose_bmi_interaction" in rec:
        gluc_bmi_inter = float(rec["glucose_bmi_interaction"])
    else:
        gluc_bmi_inter = glucose * pima_bmi

    if "high_pedigree" in rec:
        high_ped = int(rec["high_pedigree"])
    else:
        high_ped = 1 if pedigree >= 0.527 else 0

    m3_row = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": bp,
        "SkinThickness": skin,
        "Insulin": insulin,
        "BMI": pima_bmi,
        "DiabetesPedigreeFunction": pedigree,
        "Age": pima_age,
        "glucose_category": glucose_cat,
        "bmi_category": pima_bmi_cat,
        "age_group": pima_age_grp,
        "glucose_bmi_interaction": gluc_bmi_inter,
        "high_pedigree": high_ped,
    }])[PIMA_FEATURES]

    prob_m3 = float(m3_model.predict_proba(m3_row)[0][1])

    return prob_m1, prob_m2, prob_m3


# ══════════════════════════════════════════════════════════════════════
# Below here: the paper's own definitions
# ══════════════════════════════════════════════════════════════════════

def coverage(rec, model_key):
    """
    c_k(q) = |supplied ∩ F_k| / |F_k|

    A field is "supplied" if its key is present in rec AND the value
    is not None.  Engineered features count as supplied if their
    parent raw fields are supplied (the rec-building logic in
    load_cohort pre-computes them when possible).
    """
    F_k = REQUIRED_FIELDS[model_key]
    total = len(F_k)
    supplied = 0
    for f in F_k:
        # Direct match
        if f in rec and rec[f] is not None:
            supplied += 1
            continue
        # M1 age_group / bmi_category may be stored with prefix
        if model_key == "M1" and f == "age_group" and "m1_age_group" in rec and rec["m1_age_group"] is not None:
            supplied += 1
            continue
        if model_key == "M1" and f == "bmi_category" and "m1_bmi_category" in rec and rec["m1_bmi_category"] is not None:
            supplied += 1
            continue
        # M3 bmi_category / age_group may be stored with prefix
        if model_key == "M3" and f == "bmi_category" and "pima_bmi_category" in rec and rec["pima_bmi_category"] is not None:
            supplied += 1
            continue
        if model_key == "M3" and f == "age_group" and "pima_age_group" in rec and rec["pima_age_group"] is not None:
            supplied += 1
            continue
    return supplied / total


def w_cov(rec):
    """
    Coverage-only weighting (the paper's proposed rule).

    W_k(q) = c_k(q) / Σ_j c_j(q)
    Returns None when total coverage is 0 (query refused).
    """
    c1 = coverage(rec, "M1")
    c2 = coverage(rec, "M2")
    c3 = coverage(rec, "M3")
    total = c1 + c2 + c3
    if total < 1e-10:
        return None
    return c1 / total, c2 / total, c3 / total


def w_cov_conf(rec, probs):
    """
    Coverage × confidence weighting (REJECTED ablation variant).

    This multiplies coverage by output confidence: 2*|p - 0.5|.
    Kept only so the ablation is reproducible.  NOT the default.
    """
    eps = 0.05
    c1 = coverage(rec, "M1")
    c2 = coverage(rec, "M2")
    c3 = coverage(rec, "M3")
    p1, p2, p3 = probs
    conf1 = 2.0 * abs(p1 - 0.5)
    conf2 = 2.0 * abs(p2 - 0.5)
    conf3 = 2.0 * abs(p3 - 0.5)
    ew1 = c1 * (conf1 + eps)
    ew2 = c2 * (conf2 + eps)
    ew3 = c3 * (conf3 + eps)
    total = ew1 + ew2 + ew3
    if total < 1e-10:
        return 1/3, 1/3, 1/3
    return ew1 / total, ew2 / total, ew3 / total


def w_equal():
    """Equal weights — 1/3 each."""
    return 1/3, 1/3, 1/3


def w_two_point(rec):
    """
    Two-point schedule (from manuscript).

    A(q) = 1 if patient supplies both a recent HbA1c value and a blood-glucose reading:
        W = (0.40, 0.35, 0.25)
    Else:
        W = (0.25, 0.40, 0.35)
    """
    has_hba1c = ("HbA1c_level" in rec and rec["HbA1c_level"] is not None)
    has_glucose = ("blood_glucose_level" in rec and rec["blood_glucose_level"] is not None)
    if has_hba1c and has_glucose:
        return 0.40, 0.35, 0.25
    else:
        return 0.25, 0.40, 0.35


def route_to_most_complete(rec, probs):
    """
    Route to the model with highest coverage.
    Ties broken by model order (M1 > M2 > M3).
    """
    c1 = coverage(rec, "M1")
    c2 = coverage(rec, "M2")
    c3 = coverage(rec, "M3")
    p1, p2, p3 = probs
    best_c = max(c1, c2, c3)
    if c1 >= best_c - 1e-9:
        return p1
    elif c2 >= best_c - 1e-9:
        return p2
    else:
        return p3


def ensemble_predict(rec, probs, rule):
    """
    Apply a weighting rule and return the ensemble probability.

    rule: "cov" | "cov_conf" | "equal" | "two_point" | "route"
    Returns None if rule == "cov" and total coverage is 0 (refused).
    """
    p1, p2, p3 = probs
    if rule == "cov":
        w = w_cov(rec)
        if w is None:
            return None
        w1, w2, w3 = w
        return w1 * p1 + w2 * p2 + w3 * p3
    elif rule == "cov_conf":
        w1, w2, w3 = w_cov_conf(rec, probs)
        return w1 * p1 + w2 * p2 + w3 * p3
    elif rule == "equal":
        w1, w2, w3 = w_equal()
        return w1 * p1 + w2 * p2 + w3 * p3
    elif rule == "two_point":
        w1, w2, w3 = w_two_point(rec)
        return w1 * p1 + w2 * p2 + w3 * p3
    elif rule == "route":
        return route_to_most_complete(rec, probs)
    else:
        raise ValueError(f"Unknown rule: {rule}")


def mask_record(rec, drop_rate, rng):
    """
    Mask each supplied RAW field independently with probability drop_rate,
    then re-derive all engineered features from whichever raw parents survived.
    If a parent did not survive, the derived feature is absent.
    """
    raw_field_names = {
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
        "BMI", "bmi", "DiabetesPedigreeFunction", "Age", "age",
        "hypertension", "heart_disease", "gender_male", "smoking_risk", "smoking_unknown",
        "HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack",
        "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "DiffWalk",
        "poor_health_days", "low_income_no_doc", "HbA1c_level", "blood_glucose_level"
    }

    masked = {}
    # Step 1: Drop raw fields independently with probability drop_rate
    for k, v in rec.items():
        if k in raw_field_names:
            if rng.random() >= drop_rate:
                masked[k] = v

    # Step 2: Re-derive engineered features from surviving raw parents

    # 1. glucose_category (M3 / Pima)
    if "Glucose" in masked:
        g = masked["Glucose"]
        masked["glucose_category"] = 0 if g < 100 else (1 if g < 126 else 2)

    # 2. bmi_category (Pima / M1)
    if "BMI" in masked and "Glucose" in rec:
        b = masked["BMI"]
        masked["bmi_category"] = 0 if b < 18.5 else (1 if b < 25 else (2 if b < 30 else 3))
    elif "bmi" in masked and "Glucose" not in rec and "bmi_category" in rec:
        b = masked["bmi"]
        masked["bmi_category"] = 0 if b <= 18.5 else (1 if b <= 25 else (2 if b <= 30 else 3))

    # 3. m1_bmi_category
    if "m1_bmi_category" in rec:
        b = masked.get("bmi", masked.get("BMI"))
        if b is not None:
            masked["m1_bmi_category"] = 0 if b <= 18.5 else (1 if b <= 25 else (2 if b <= 30 else 3))

    # 4. pima_bmi_category
    if "pima_bmi_category" in rec:
        b = masked.get("BMI", masked.get("bmi"))
        if b is not None:
            masked["pima_bmi_category"] = 0 if b < 18.5 else (1 if b < 25 else (2 if b < 30 else 3))

    # 5. age_group (Pima / Clinical)
    if "Age" in masked and "Glucose" in rec:
        a = masked["Age"]
        masked["age_group"] = 0 if a < 30 else (1 if a < 45 else (2 if a < 60 else 3))
    elif "age" in masked and "Glucose" not in rec and "age_group" in rec:
        a = masked["age"]
        masked["age_group"] = 0 if a <= 18 else (1 if a <= 30 else (2 if a <= 45 else (3 if a <= 60 else 4)))

    # 6. m1_age_group
    if "m1_age_group" in rec:
        a = masked.get("age", masked.get("Age"))
        if a is not None:
            masked["m1_age_group"] = 0 if a <= 18 else (1 if a <= 30 else (2 if a <= 45 else (3 if a <= 60 else 4)))

    # 7. pima_age_group
    if "pima_age_group" in rec:
        a = masked.get("Age", masked.get("age"))
        if a is not None:
            masked["pima_age_group"] = 0 if a < 30 else (1 if a < 45 else (2 if a < 60 else 3))

    # 8. age_senior (M2 / BRFSS)
    if "age_senior" in rec:
        a = masked.get("Age", masked.get("age"))
        if a is not None:
            masked["age_senior"] = 1 if a >= 60 else 0

    # 9. glucose_bmi_interaction (M3)
    if "Glucose" in masked:
        b = masked.get("BMI", masked.get("bmi"))
        if b is not None:
            masked["glucose_bmi_interaction"] = masked["Glucose"] * b

    # 10. high_pedigree (M3)
    if "DiabetesPedigreeFunction" in masked:
        dpf = masked["DiabetesPedigreeFunction"]
        masked["high_pedigree"] = 1 if dpf >= 0.527 else 0

    # 11. multi_risk (M2)
    risk_parents = ["HighBP", "HighChol", "Stroke", "HeartDiseaseorAttack", "DiffWalk"]
    risk_in_rec = [f for f in risk_parents if f in rec]
    if risk_in_rec and all(f in masked for f in risk_in_rec):
        masked["multi_risk"] = sum(int(masked[f]) for f in risk_in_rec)

    return masked


def mean_coverage(rec):
    """Mean coverage across all 3 models: c̄ = (c1 + c2 + c3) / 3."""
    return (coverage(rec, "M1") + coverage(rec, "M2") + coverage(rec, "M3")) / 3


# ── Experiment Verify: Unmasked point estimates across all rules ──────

def experiment_verify(cohort, seed=42):
    """
    Unmasked baseline: standard test split, no masking, point estimates across all rules.
    Used for verification check.
    """
    print(f"  [Verify] cohort={cohort}, seed={seed}: training specialists...", flush=True)
    models = train_specialists(seed)
    records, y_true = load_cohort(cohort, seed)
    n = len(y_true)
    print(f"  [Verify] {n} test records, predicting...", flush=True)

    rules = ["cov", "cov_conf", "equal", "two_point", "route"]
    probs_all = {r: [] for r in rules}
    cbar_all = []
    y_valid = []
    refusals = 0

    for i, rec in enumerate(records):
        if w_cov(rec) is None:
            refusals += 1
            continue
        p1, p2, p3 = predict_one(rec, models)
        probs_triple = (p1, p2, p3)
        for r in rules:
            probs_all[r].append(ensemble_predict(rec, probs_triple, r))
        cbar_all.append(mean_coverage(rec))
        y_valid.append(y_true[i])

    y_valid = np.array(y_valid)
    result = {"refusals": refusals, "total": n, "evaluated": len(y_valid)}
    for r in rules:
        probs = np.array(probs_all[r])
        preds = (probs >= 0.5).astype(int)
        f1 = f1_score(y_valid, preds, zero_division=0)
        try:
            auc = roc_auc_score(y_valid, probs)
        except ValueError:
            auc = float('nan')
        result[r] = {
            "f1": round(f1, 4),
            "auc": round(auc, 4),
            "mean_cbar": round(float(np.mean(cbar_all)), 4) if len(cbar_all) > 0 else 0.0,
        }

    print(f"  [Verify] Results (Refusals: {refusals}/{n}):", flush=True)
    for r in rules:
        m = result[r]
        print(f"      {r:20s}  F1={m['f1']:.4f}  AUC={m['auc']:.4f}  cbar={m['mean_cbar']:.4f}")

    return result


# ── Experiment B: Stratified percentile bootstrap CI (B=2000) ────────

def experiment_b(cohort, seed=42, B=2000):
    """
    Table VI: Stratified percentile bootstrap confidence intervals (B=2000)
    for the coverage rule (cov) on unmasked cohort test split.
    """
    print(f"\n  [B] cohort={cohort}, seed={seed}: training specialists...", flush=True)
    models = train_specialists(seed)
    records, y_true = load_cohort(cohort, seed)
    n = len(y_true)
    print(f"  [B] {n} test records, evaluating coverage rule...", flush=True)

    scores_list = []
    y_list = []
    refusals = 0

    for i, rec in enumerate(records):
        if w_cov(rec) is None:
            refusals += 1
            continue
        p1, p2, p3 = predict_one(rec, models)
        s = ensemble_predict(rec, (p1, p2, p3), "cov")
        if s is None:
            refusals += 1
            continue
        scores_list.append(s)
        y_list.append(y_true[i])

    s = np.array(scores_list)
    y = np.array(y_list)
    n_eval = len(y)

    # Point estimates on unresampled data
    preds = (s >= 0.5).astype(int)
    f1_point = float(f1_score(y, preds, zero_division=0))
    try:
        auc_point = float(roc_auc_score(y, s))
    except ValueError:
        auc_point = float('nan')

    # Stratified percentile bootstrap (B = 2000)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)

    boot_rng = np.random.RandomState(seed * 1000 + 777)
    boot_f1s = np.empty(B)
    boot_aucs = np.empty(B)

    for b in range(B):
        sample_pos = pos_idx[boot_rng.randint(0, n_pos, size=n_pos)]
        sample_neg = neg_idx[boot_rng.randint(0, n_neg, size=n_neg)]
        boot_sample = np.concatenate([sample_pos, sample_neg])

        y_b = y[boot_sample]
        s_b = s[boot_sample]

        preds_b = (s_b >= 0.5).astype(int)
        boot_f1s[b] = f1_score(y_b, preds_b, zero_division=0)
        try:
            boot_aucs[b] = roc_auc_score(y_b, s_b)
        except ValueError:
            boot_aucs[b] = float('nan')

    f1_ci_lo = float(np.percentile(boot_f1s, 2.5))
    f1_ci_hi = float(np.percentile(boot_f1s, 97.5))
    auc_ci_lo = float(np.percentile(boot_aucs, 2.5))
    auc_ci_hi = float(np.percentile(boot_aucs, 97.5))

    formatted_f1 = f"{f1_point:.3f} [{f1_ci_lo:.3f}, {f1_ci_hi:.3f}]"
    formatted_auc = f"{auc_point:.3f} [{auc_ci_lo:.3f}, {auc_ci_hi:.3f}]"

    result = {
        "cohort": cohort,
        "seed": seed,
        "n_total": n,
        "n_eval": n_eval,
        "refusals": refusals,
        "B": B,
        "cov": {
            "f1_point": round(f1_point, 4),
            "f1_ci": [round(f1_ci_lo, 4), round(f1_ci_hi, 4)],
            "f1_formatted": formatted_f1,
            "auc_point": round(auc_point, 4),
            "auc_ci": [round(auc_ci_lo, 4), round(auc_ci_hi, 4)],
            "auc_formatted": formatted_auc,
        }
    }

    print(f"\n  [B] Results for {cohort} (N={n_eval}, Refusals={refusals}):", flush=True)
    print(f"      cov F1:      {formatted_f1}", flush=True)
    print(f"      cov ROC-AUC: {formatted_auc}\n", flush=True)

    return result


# ── Experiment A: All-partial coverage sweep ─────────────────────────

def experiment_a(cohort, seed, drop_rates=(0.25, 0.50, 0.75)):
    """
    Mask each supplied raw field independently at each drop rate and re-derive.
    Returns dict of {drop_rate: {refusals: int, total: int, rule: {f1, auc, mean_cbar}}}.
    """
    print(f"  [A] cohort={cohort}, seed={seed}: training specialists...", flush=True)
    models = train_specialists(seed)
    records, y_true = load_cohort(cohort, seed)
    n = len(y_true)

    rules = ["cov", "cov_conf", "equal", "two_point", "route"]
    result = {}

    for dr in drop_rates:
        print(f"  [A] drop_rate={dr:.2f}, masking {n} records...", flush=True)
        rng = np.random.RandomState(seed * 1000 + int(dr * 100))

        probs_all = {r: [] for r in rules}
        cbar_all = []
        y_valid = []
        refusals = 0

        for i, rec in enumerate(records):
            masked_rec = mask_record(rec, dr, rng)
            if w_cov(masked_rec) is None:
                refusals += 1
                continue

            p1, p2, p3 = predict_one(masked_rec, models)
            probs_triple = (p1, p2, p3)

            for r in rules:
                pred_val = ensemble_predict(masked_rec, probs_triple, r)
                probs_all[r].append(pred_val)

            cbar_all.append(mean_coverage(masked_rec))
            y_valid.append(y_true[i])

        y_valid = np.array(y_valid)
        dr_result = {
            "refusals": refusals,
            "total": n,
            "evaluated": len(y_valid),
        }
        for r in rules:
            probs = np.array(probs_all[r])
            if len(probs) > 0:
                preds = (probs >= 0.5).astype(int)
                f1 = f1_score(y_valid, preds, zero_division=0)
                try:
                    auc = roc_auc_score(y_valid, probs)
                except ValueError:
                    auc = float('nan')
                mean_cbar = float(np.mean(cbar_all))
            else:
                f1 = 0.0
                auc = float('nan')
                mean_cbar = 0.0

            dr_result[r] = {
                "f1": round(f1, 4),
                "auc": round(auc, 4),
                "mean_cbar": round(mean_cbar, 4),
            }

        result[str(dr)] = dr_result
        print(f"  [A] drop={dr:.0%} (Refusals: {refusals}/{n}):", flush=True)
        for r in rules:
            m = dr_result[r]
            print(f"      {r:20s}  F1={m['f1']:.4f}  AUC={m['auc']:.4f}  cbar={m['mean_cbar']:.4f}")

    return result


# ── CLI ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Rerun for v7 paper tables")
    parser.add_argument("--only", choices=["a", "b", "verify"], default=None,
                        help="Run only experiment A, B (bootstrap), or verify (unmasked point estimate)")
    parser.add_argument("--cohort", default="pima",
                        choices=["pima", "clinical", "brfss"],
                        help="Which cohort to evaluate on")
    parser.add_argument("--seeds", type=int, default=1,
                        help="Number of seeds (default: 1, starting from 42)")
    args = parser.parse_args()

    seeds = list(range(42, 42 + args.seeds))
    run_a = args.only in (None, "a")
    run_b = args.only in (None, "b")
    run_verify = args.only == "verify"

    out_path = BASE_DIR / "rerun_results.json"
    all_results = {}
    if out_path.exists():
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                all_results = json.load(f)
        except Exception:
            all_results = {}

    all_results["last_cohort"] = args.cohort
    all_results["last_seeds"] = seeds

    # ── Experiment Verify ─────────────────────────────────────────────
    if run_verify:
        print(f"\n{'='*70}")
        print(f"  EXPERIMENT VERIFY — Unmasked Point Estimates ({args.cohort})")
        print(f"{'='*70}")
        verify_results = {}
        for seed in seeds:
            verify_results[str(seed)] = experiment_verify(args.cohort, seed)
        all_results.setdefault("experiment_verify", {})[args.cohort] = verify_results

    # ── Experiment B: Bootstrap CI ────────────────────────────────────
    if run_b:
        print(f"\n{'='*70}")
        print(f"  EXPERIMENT B — Stratified Percentile Bootstrap CI ({args.cohort})")
        print(f"{'='*70}")
        b_results = {}
        for seed in seeds:
            b_results[str(seed)] = experiment_b(args.cohort, seed)
        all_results.setdefault("experiment_b", {})[args.cohort] = b_results

    # ── Experiment A: Coverage Sweep ──────────────────────────────────
    if run_a:
        print(f"\n{'='*70}")
        print(f"  EXPERIMENT A — All-partial coverage sweep ({args.cohort})")
        print(f"{'='*70}")
        a_results = {}
        for seed in seeds:
            a_results[str(seed)] = experiment_a(args.cohort, seed)
        all_results.setdefault("experiment_a", {})[args.cohort] = a_results

        # Aggregate A across seeds with sample SD (ddof=1)
        if len(seeds) > 1:
            drop_rates = list(a_results[str(seeds[0])].keys())
            rules = ["cov", "cov_conf", "equal", "two_point", "route"]
            a_agg = {}
            for dr in drop_rates:
                dr_agg = {}
                refusals_list = [a_results[str(s)][dr]["refusals"] for s in seeds]
                dr_agg["refusals_mean"] = round(float(np.mean(refusals_list)), 2)
                dr_agg["refusals_std"] = round(float(np.std(refusals_list, ddof=1)), 2)
                for r in rules:
                    f1s = [a_results[str(s)][dr][r]["f1"] for s in seeds]
                    aucs = [a_results[str(s)][dr][r]["auc"] for s in seeds]
                    cbars = [a_results[str(s)][dr][r]["mean_cbar"] for s in seeds]
                    dr_agg[r] = {
                        "f1_mean": round(float(np.mean(f1s)), 4),
                        "f1_std": round(float(np.std(f1s, ddof=1)), 4),
                        "auc_mean": round(float(np.mean(aucs)), 4),
                        "auc_std": round(float(np.std(aucs, ddof=1)), 4),
                        "cbar_mean": round(float(np.mean(cbars)), 4),
                        "cbar_std": round(float(np.std(cbars, ddof=1)), 4),
                    }
                a_agg[dr] = dr_agg
            all_results.setdefault("experiment_a_agg", {})[args.cohort] = a_agg

            print(f"\n  Aggregated A ({len(seeds)} seeds: {seeds}) for {args.cohort}:")
            for dr in drop_rates:
                print(f"\n  drop_rate = {dr} (Mean refusals: {a_agg[dr]['refusals_mean']:.1f} ± {a_agg[dr]['refusals_std']:.1f}):")
                for r in rules:
                    m = a_agg[dr][r]
                    print(f"    {r:20s}  F1={m['f1_mean']:.4f}±{m['f1_std']:.4f}"
                          f"  AUC={m['auc_mean']:.4f}±{m['auc_std']:.4f}"
                          f"  cbar={m['cbar_mean']:.4f}")

    # ── Save ─────────────────────────────────────────────────────────
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n[OK] Saved: {out_path}")


if __name__ == "__main__":
    main()
