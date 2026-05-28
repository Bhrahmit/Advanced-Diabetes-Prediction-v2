#!/usr/bin/env python3
"""
BRFSS 2015 Diabetes Lifestyle Model Training Script
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, classification_report
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Update this path to the BRFSS dataset location
CSV_PATH = r"C:\Users\Smit Kumavat\Desktop\Advanced Diabetes Prediction\Dataset\diabetes_binary_health_indicators_BRFSS2015.csv"

def main():
    print("=" * 60)
    print("STEP 1: Loading Dataset")
    print("=" * 60)
    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        print(f"Error: {CSV_PATH} not found. Please place the dataset in the project directory.")
        return
    
    print(f"Loaded dataset with shape: {df.shape}")

    print("\n" + "=" * 60)
    print("STEP 2: Feature Engineering")
    print("=" * 60)
    
    # Target
    df["Diabetes_binary"] = df["Diabetes_binary"].astype(int)
    
    # Engineered features
    df["multi_risk"] = (df["HighBP"] + df["HighChol"] + df["Stroke"] +
                        df["HeartDiseaseorAttack"] + df["DiffWalk"])
    df["age_senior"] = (df["Age"] >= 9).astype(int)
    df["poor_health_days"] = df["MentHlth"] + df["PhysHlth"]
    df["low_income_no_doc"] = ((df["Income"] <= 3) & (df["NoDocbcCost"] == 1)).astype(int)
    
    BRFSS_FEATURES_ORIGINAL = [
        "HighBP", "HighChol", "CholCheck", "Stroke", 
        "HeartDiseaseorAttack", "PhysActivity", "Fruits", 
        "Veggies", "HvyAlcoholConsump", "DiffWalk"
    ]
    BRFSS_FEATURES_ENGINEERED = [
        "multi_risk", "age_senior", "poor_health_days", "low_income_no_doc"
    ]
    BRFSS_ALL_FEATURES = BRFSS_FEATURES_ORIGINAL + BRFSS_FEATURES_ENGINEERED
    
    X = df[BRFSS_ALL_FEATURES]
    y = df["Diabetes_binary"]
    
    print(f"Features ({len(BRFSS_ALL_FEATURES)}): {BRFSS_ALL_FEATURES}")

    print("\n" + "=" * 60)
    print("STEP 3: Stratified Train/Test Split")
    print("=" * 60)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    print("\n" + "=" * 60)
    print("STEP 4: Training Pipeline (SMOTE + XGBoost)")
    print("=" * 60)
    
    CONTINUOUS = ["poor_health_days", "multi_risk"]
    PASSTHROUGH = [f for f in BRFSS_ALL_FEATURES if f not in CONTINUOUS]
    
    preprocessor = ColumnTransformer([
        ("scale", StandardScaler(), CONTINUOUS),
        ("pass",  "passthrough",    PASSTHROUGH),
    ])
    
    brfss_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42, k_neighbors=5)),
        ("model", XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    
    print("Fitting model...")
    brfss_pipeline.fit(X_train, y_train)

    print("\n" + "=" * 60)
    print("STEP 5: Evaluation")
    print("=" * 60)
    
    y_pred = brfss_pipeline.predict(X_test)
    y_prob = brfss_pipeline.predict_proba(X_test)[:, 1]
    
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    avg_precision = average_precision_score(y_test, y_prob)
    
    print(f"F1-Score:        {f1:.4f}")
    print(f"ROC-AUC:         {roc_auc:.4f}")
    print(f"Avg Precision:   {avg_precision:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\n" + "=" * 60)
    print("STEP 6: Save Model and Features")
    print("=" * 60)
    
    joblib.dump(brfss_pipeline, "brfss_model.pkl")
    joblib.dump(BRFSS_ALL_FEATURES, "brfss_features.pkl")
    
    print("[OK] Saved brfss_model.pkl")
    print("[OK] Saved brfss_features.pkl")
    
    plt.figure(figsize=(6, 4))
    plt.hist(y_prob[y_test == 0], bins=50, alpha=0.5, label='Class 0', density=True)
    plt.hist(y_prob[y_test == 1], bins=50, alpha=0.5, label='Class 1', density=True)
    plt.legend()
    plt.title("Predicted Probabilities Distribution")
    plt.savefig("brfss_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[OK] Saved brfss_evaluation.png")

if __name__ == "__main__":
    main()