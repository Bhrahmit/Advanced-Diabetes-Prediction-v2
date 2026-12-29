#!/usr/bin/env python3
"""
cohorts.py — Load all 3 datasets with the same cleaning / feature-engineering
             as the training scripts, mirroring app.py field-defaulting.

Returns (X_train, X_test, y_train, y_test) tuples with:
    random_state=42, test_size=0.20, stratified on y
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "Dataset"
MODELS_DIR = BASE_DIR / "models"

# ═══════════════════════════════════════════════════════════════════════════
#  Feature lists — must match training scripts + app.py exactly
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

# Feature subsets for preprocessing
PIMA_CONTINUOUS = [
    "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
    "DiabetesPedigreeFunction", "Age", "glucose_bmi_interaction", "Pregnancies",
]
PIMA_PASSTHROUGH = [f for f in PIMA_FEATURES if f not in PIMA_CONTINUOUS]

BRFSS_CONTINUOUS = ["poor_health_days", "multi_risk"]
BRFSS_PASSTHROUGH = [f for f in BRFSS_FEATURES if f not in BRFSS_CONTINUOUS]

# ═══════════════════════════════════════════════════════════════════════════
#  Defaults used by app.py when fields are not supplied
# ═══════════════════════════════════════════════════════════════════════════

PIMA_DEFAULTS = {
    "Glucose": 117.0,           # dataset median after zero-imputation
    "BloodPressure": 72.0,      # dataset median
    "SkinThickness": 27.0,      # dataset median
    "Insulin": 79.8,            # dataset median
    "Pregnancies": 0,
    "DiabetesPedigreeFunction": 0.1,  # baseline (no family history)
}


# ═══════════════════════════════════════════════════════════════════════════
#  CLINICAL dataset
# ═══════════════════════════════════════════════════════════════════════════

def load_clinical(random_state=42):
    """Load the diabetes_prediction_dataset.csv with same preprocessing
    as train_clinical.py.  Returns (X_train, X_test, y_train, y_test, df_clean)."""

    csv_path = DATASET_DIR / "diabetes_prediction_dataset.csv"
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    # Cleaning — same as train_clinical.py
    df = df[df["gender"] != "Other"]
    df = df[df["age"] >= 1]
    df["bmi"] = df["bmi"].clip(lower=10, upper=60)

    # Feature engineering
    df["smoking_unknown"] = (df["smoking_history"] == "No Info").astype(int)
    smoking_risk_map = {
        "No Info": 0, "never": 0, "not current": 1,
        "ever": 2, "current": 3, "former": 4,
    }
    df["smoking_risk"] = df["smoking_history"].map(smoking_risk_map)
    df["gender_male"] = (df["gender"] == "Male").astype(int)
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 18, 30, 45, 60, 80], labels=[0, 1, 2, 3, 4]
    ).astype(int)
    df["bmi_category"] = pd.cut(
        df["bmi"], bins=[0, 18.5, 25, 30, 60], labels=[0, 1, 2, 3]
    ).astype(int)

    X = df[CLINICAL_FEATURES]
    y = df["diabetes"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, df


# ═══════════════════════════════════════════════════════════════════════════
#  BRFSS dataset
# ═══════════════════════════════════════════════════════════════════════════

def load_brfss(random_state=42):
    """Load BRFSS 2015 with same preprocessing as train_brfss.py.
    Returns (X_train, X_test, y_train, y_test, df)."""

    csv_path = DATASET_DIR / "diabetes_binary_health_indicators_BRFSS2015.csv"
    df = pd.read_csv(csv_path)
    df["Diabetes_binary"] = df["Diabetes_binary"].astype(int)

    # Feature engineering — same as train_brfss.py
    df["multi_risk"] = (df["HighBP"] + df["HighChol"] + df["Stroke"] +
                        df["HeartDiseaseorAttack"] + df["DiffWalk"])
    df["age_senior"] = (df["Age"] >= 9).astype(int)
    df["poor_health_days"] = df["MentHlth"] + df["PhysHlth"]
    df["low_income_no_doc"] = (
        (df["Income"] <= 3) & (df["NoDocbcCost"] == 1)
    ).astype(int)

    X = df[BRFSS_FEATURES]
    y = df["Diabetes_binary"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, df


# ═══════════════════════════════════════════════════════════════════════════
#  PIMA dataset
# ═══════════════════════════════════════════════════════════════════════════

def load_pima(random_state=42, train_only_medians=False):
    """Load Pima Indians with same preprocessing as train_pima.py.

    If train_only_medians=True, apply the data-leak fix:
      split FIRST, compute medians from training rows only, then impute.
    Otherwise, replicate the original (leaky) behaviour.

    Returns (X_train, X_test, y_train, y_test, df).
    """

    csv_path = DATASET_DIR / "pima_indians_diabetes.csv"
    cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    df = pd.read_csv(csv_path, header=None, names=cols)

    cols_to_impute = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

    if train_only_medians:
        # Fix: split first, then impute from train only
        # Replace zeros with NaN everywhere first
        for col in cols_to_impute:
            df[col] = df[col].replace(0, np.nan)

        # Split BEFORE imputation
        X_raw = df.drop("Outcome", axis=1)
        y = df["Outcome"]
        train_idx, test_idx = train_test_split(
            df.index, test_size=0.20, random_state=random_state, stratify=y
        )

        # Compute medians from TRAINING rows only
        train_medians = {}
        for col in cols_to_impute:
            train_medians[col] = df.loc[train_idx, col].median()

        # Impute both splits using train medians
        for col in cols_to_impute:
            df[col] = df[col].fillna(train_medians[col])

        # Engineer features from imputed values
        df = _engineer_pima_features(df)

        X = df[PIMA_FEATURES]
        y = df["Outcome"]
        X_train = X.loc[train_idx]
        X_test = X.loc[test_idx]
        y_train = y.loc[train_idx]
        y_test = y.loc[test_idx]

        return X_train, X_test, y_train, y_test, df

    else:
        # Original (leaky) behaviour: impute on full dataset, then split
        for col in cols_to_impute:
            df[col] = df[col].replace(0, np.nan)
            df[col] = df[col].fillna(df[col].median())

        df = _engineer_pima_features(df)

        X = df[PIMA_FEATURES]
        y = df["Outcome"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=random_state, stratify=y
        )
        return X_train, X_test, y_train, y_test, df


def _engineer_pima_features(df):
    """Apply Pima feature engineering (mirrors train_pima.py exactly)."""
    df['glucose_category'] = pd.cut(
        df['Glucose'], bins=[-np.inf, 99.9, 125.9, np.inf], labels=[0, 1, 2]
    ).astype(int)
    df['bmi_category'] = pd.cut(
        df['BMI'], bins=[-np.inf, 18.49, 24.99, 29.99, np.inf], labels=[0, 1, 2, 3]
    ).astype(int)
    df['age_group'] = pd.cut(
        df['Age'], bins=[-np.inf, 29.9, 44.9, 59.9, np.inf], labels=[0, 1, 2, 3]
    ).astype(int)
    df['glucose_bmi_interaction'] = df['Glucose'] * df['BMI']
    df['high_pedigree'] = (df['DiabetesPedigreeFunction'] >= 0.527).astype(int)
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  Cross-dataset feature builders (mirrors app.py / stress_test_pima.py)
# ═══════════════════════════════════════════════════════════════════════════

def build_brfss_from_clinical(row):
    """Approximate BRFSS feature vector from a clinical-dataset row.
    Same as train_stacked_ensemble.py / stress_test_pima.py."""
    high_bp = int(row.get("hypertension", 0))
    heart_d = int(row.get("heart_disease", 0))
    age = int(row["age"])
    multi_risk = high_bp + heart_d
    age_senior = 1 if age >= 60 else 0
    return [high_bp, 0, 1, 0, heart_d, 1, 0, 0, 0, 0,
            multi_risk, age_senior, 0, 0]


def build_pima_from_clinical(row, glucose=None, blood_glucose_level=None):
    """Approximate Pima feature vector from a clinical-dataset row.
    If glucose / blood_glucose_level is provided, use it; otherwise use default 117.0.
    Same defaulting logic as app.py engineer_features_pima()."""
    gluc = 117.0
    if glucose is not None:
        gluc = float(glucose)
    elif blood_glucose_level is not None:
        gluc = float(blood_glucose_level)

    bmi = float(row["bmi"])
    bp = 72.0
    skin = 27.0
    insulin = 79.8
    pedigree = 0.1
    age = float(row["age"])

    gc = 0 if gluc < 100 else (1 if gluc < 126 else 2)
    bc = 0 if bmi < 18.5 else (1 if bmi < 25 else (2 if bmi < 30 else 3))
    ag = 0 if age < 30 else (1 if age < 45 else (2 if age < 60 else 3))

    return [0, gluc, bp, skin, insulin, bmi, pedigree, age,
            gc, bc, ag, gluc * bmi, int(pedigree >= 0.527)]


def build_pima_from_clinical_with_labs(row, has_lab=True):
    """Build Pima features from a clinical row, optionally including lab values.
    When has_lab=True and HbA1c_level/blood_glucose_level columns exist, use them."""
    if has_lab:
        gluc = row.get("blood_glucose_level", None)
        if gluc is None or (isinstance(gluc, float) and np.isnan(gluc)):
            gluc = 117.0
        else:
            gluc = float(gluc)
    else:
        gluc = 117.0

    bmi = float(row["bmi"])
    bp = 72.0
    skin = 27.0
    insulin = 79.8
    pedigree = 0.1
    age = float(row["age"])

    gc = 0 if gluc < 100 else (1 if gluc < 126 else 2)
    bc = 0 if bmi < 18.5 else (1 if bmi < 25 else (2 if bmi < 30 else 3))
    ag = 0 if age < 30 else (1 if age < 45 else (2 if age < 60 else 3))

    return [0, gluc, bp, skin, insulin, bmi, pedigree, age,
            gc, bc, ag, gluc * bmi, int(pedigree >= 0.527)]


if __name__ == "__main__":
    print("=== Clinical ===")
    Xtr, Xte, ytr, yte, _ = load_clinical()
    print(f"  Train: {len(Xtr)}  Test: {len(Xte)}  Pos rate: {yte.mean():.3f}")

    print("\n=== BRFSS ===")
    Xtr, Xte, ytr, yte, _ = load_brfss()
    print(f"  Train: {len(Xtr)}  Test: {len(Xte)}  Pos rate: {yte.mean():.3f}")

    print("\n=== Pima (original) ===")
    Xtr, Xte, ytr, yte, _ = load_pima()
    print(f"  Train: {len(Xtr)}  Test: {len(Xte)}  Pos rate: {yte.mean():.3f}")

    print("\n=== Pima (train-only medians) ===")
    Xtr, Xte, ytr, yte, _ = load_pima(train_only_medians=True)
    print(f"  Train: {len(Xtr)}  Test: {len(Xte)}  Pos rate: {yte.mean():.3f}")
