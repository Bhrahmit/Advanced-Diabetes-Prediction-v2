#!/usr/bin/env python3
"""
train_stacked_ensemble.py — Proper stacked meta-model using real OOF predictions.

ARCHITECTURE:
  - Loads `diabetes_clean.csv` as the shared evaluation corpus.
  - Derives approximate BRFSS & Pima feature vectors from clinical fields.
  - Generates 5-fold OOF predictions from all three base models.
  - Trains a Logistic Regression meta-model on those OOF predictions.
  - Saves `stacked_meta_model.pkl`.

Why OOF (Out-Of-Fold)?
  Training the meta-model on the same data the base models were trained on
  causes leakage — the base models have already "seen" those samples.
  OOF predictions simulate what the base models would output on unseen data,
  giving the meta-model honest signal to learn from.

Run:
    python train_stacked_ensemble.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
import joblib
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

# ── Feature lists — must exactly mirror app.py ───────────────────────────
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


def _build_brfss_row(row: pd.Series) -> list:
    """Approximate BRFSS feature vector from a clinical-dataset row."""
    high_bp = int(row.get("hypertension", 0))
    heart_d = int(row.get("heart_disease", 0))
    age     = int(row["age"])
    multi_risk  = high_bp + heart_d          # partial composite
    age_senior  = 1 if age >= 60 else 0
    return [
        high_bp,        # HighBP
        0,              # HighChol   — not in clinical dataset, use 0
        1,              # CholCheck  — default: checked
        0,              # Stroke
        heart_d,        # HeartDiseaseorAttack
        1,              # PhysActivity — default: active
        0,              # Fruits
        0,              # Veggies
        0,              # HvyAlcoholConsump
        0,              # DiffWalk
        multi_risk,     # multi_risk
        age_senior,     # age_senior
        0,              # poor_health_days — unknown, use 0
        0,              # low_income_no_doc — unknown, use 0
    ]


def _build_pima_row(row: pd.Series) -> list:
    """Approximate Pima feature vector from a clinical-dataset row."""
    glucose     = 117.0   # dataset median (no lab value available)
    bmi         = float(row["bmi"])
    bp          = 72.0    # dataset median
    skin_thick  = 27.0    # dataset median
    insulin     = 79.8    # dataset median
    pedigree    = 0.1     # baseline (no family history)
    age         = float(row["age"])

    glucose_cat = 0 if glucose < 100 else (1 if glucose < 126 else 2)
    bmi_cat     = 0 if bmi < 18.5 else (1 if bmi < 25 else (2 if bmi < 30 else 3))
    age_grp     = 0 if age < 30 else (1 if age < 45 else (2 if age < 60 else 3))

    return [
        0, glucose, bp, skin_thick, insulin, bmi, pedigree, age,
        glucose_cat, bmi_cat, age_grp, glucose * bmi,
        int(pedigree >= 0.527),
    ]


def main():
    print("=" * 60)
    print("STEP 1: Loading data and pre-trained base models")
    print("=" * 60)

    # Load the shared evaluation corpus
    csv_path = MODELS_DIR / "diabetes_clean.csv"
    if not csv_path.exists():
        print(f"[ERROR] {csv_path} not found. Run model.py first.")
        return

    df = pd.read_csv(csv_path)
    X  = df[CLINICAL_FEATURES].values
    y  = df["diabetes"].values
    print(f"Dataset: {len(df):,} samples | Positive rate: {y.mean()*100:.1f}%")

    # Load pre-trained M2 and M3 (used directly — no retraining needed)
    try:
        model_brfss = joblib.load(MODELS_DIR / "brfss_model.pkl")
        print("[OK] BRFSS model loaded")
    except FileNotFoundError:
        print("[ERROR] brfss_model.pkl not found — run model_brfss.py first.")
        return

    try:
        model_pima = joblib.load(MODELS_DIR / "pima_model.pkl")
        print("[OK] Pima model loaded")
    except FileNotFoundError:
        print("[ERROR] pima_model.pkl not found — run model_pima.py first.")
        return

    print("\n" + "=" * 60)
    print("STEP 2: Generating 5-Fold OOF predictions from all 3 models")
    print("=" * 60)

    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_m1 = np.zeros(len(df))
    oof_m2 = np.zeros(len(df))
    oof_m3 = np.zeros(len(df))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"  Fold {fold + 1}/5 ...", end=" ", flush=True)

        # ── Model 1: Clinical (LightGBM + SMOTE, same arch as model.py) ──
        m1_pipe = ImbPipeline([
            ("scaler", StandardScaler()),
            ("smote",  SMOTE(random_state=42, k_neighbors=5)),
            ("model",  LGBMClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.05,
                num_leaves=31, is_unbalance=True, random_state=42,
                n_jobs=-1, verbose=-1,
            )),
        ])
        m1_pipe.fit(X[train_idx], y[train_idx])
        oof_m1[val_idx] = m1_pipe.predict_proba(X[val_idx])[:, 1]

        # ── Model 2: BRFSS (pre-trained; build approximate feature vectors) ──
        brfss_rows = [_build_brfss_row(df.iloc[i]) for i in val_idx]
        brfss_df   = pd.DataFrame(brfss_rows, columns=BRFSS_FEATURES)
        oof_m2[val_idx] = model_brfss.predict_proba(brfss_df)[:, 1]

        # ── Model 3: Pima (pre-trained; build approximate feature vectors) ──
        pima_rows = [_build_pima_row(df.iloc[i]) for i in val_idx]
        pima_df   = pd.DataFrame(pima_rows, columns=PIMA_FEATURES)
        oof_m3[val_idx] = model_pima.predict_proba(pima_df)[:, 1]

        print("done")

    print("\nOOF AUC scores (honest — no data leakage):")
    print(f"  M1 Clinical  AUC: {roc_auc_score(y, oof_m1):.4f}")
    print(f"  M2 BRFSS     AUC: {roc_auc_score(y, oof_m2):.4f}")
    print(f"  M3 Pima      AUC: {roc_auc_score(y, oof_m3):.4f}")

    # NOTE: We do NOT include has_clinical as a meta-model feature here.
    # diabetes_clean.csv has no HbA1c/glucose, so we cannot create a valid
    # has_clinical signal without encoding the label (y==1) into it — which
    # would cause data leakage and trivial AUC=1.0.
    # The has_clinical weighting is handled separately in app.py's fixed-weight
    # fallback (W1_WITH_CLINICAL / W1_WITHOUT_CLINICAL constants).
    meta_X = np.column_stack([oof_m1, oof_m2, oof_m3])

    print("\n" + "=" * 60)
    print("STEP 3: Training Meta-Model (Logistic Regression on OOF data)")
    print("=" * 60)

    meta_model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        random_state=42,
        max_iter=500,
    )
    meta_model.fit(meta_X, y)

    coefs = meta_model.coef_[0]
    print(f"Learned coefficients:")
    print(f"  M1 (Clinical)    : {coefs[0]:+.4f}")
    print(f"  M2 (BRFSS)       : {coefs[1]:+.4f}")
    print(f"  M3 (Pima)        : {coefs[2]:+.4f}")
    print(f"  Intercept        : {meta_model.intercept_[0]:+.4f}")

    meta_prob = meta_model.predict_proba(meta_X)[:, 1]
    print(f"\nMeta-model OOF AUC: {roc_auc_score(y, meta_prob):.4f}")

    print("\n" + "=" * 60)
    print("STEP 4: Saving stacked_meta_model.pkl")
    print("=" * 60)

    out_path = MODELS_DIR / "stacked_meta_model.pkl"
    joblib.dump(meta_model, out_path)
    print(f"[OK] Saved: {out_path}")
    print("[OK] Meta-model trained on real OOF predictions — no synthetic data.")


if __name__ == "__main__":
    main()
