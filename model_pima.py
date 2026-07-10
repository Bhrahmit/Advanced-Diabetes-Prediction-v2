#!/usr/bin/env python3
"""
Pima Indians Diabetes Biometric Model Training Script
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

CSV_PATH = r"Dataset\pima_indians_diabetes.csv"

def main():
    print("=" * 60)
    print("STEP 1: Loading Dataset")
    print("=" * 60)
    try:
        cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
        df = pd.read_csv(CSV_PATH, header=None, names=cols)
    except FileNotFoundError:
        print(f"Error: {CSV_PATH} not found.")
        return
    
    print(f"Loaded dataset with shape: {df.shape}")

    print("\n" + "=" * 60)
    print("STEP 2: Imputation & Feature Engineering")
    print("=" * 60)
    
    # Replace 0 with NaN for relevant columns, then impute with median
    cols_to_impute = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols_to_impute:
        df[col] = df[col].replace(0, np.nan)
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        
    # Engineered features
    # Glucose category
    df['glucose_category'] = pd.cut(df['Glucose'], bins=[-np.inf, 99.9, 125.9, np.inf], labels=[0, 1, 2]).astype(int)
    
    # BMI category
    df['bmi_category'] = pd.cut(df['BMI'], bins=[-np.inf, 18.49, 24.99, 29.99, np.inf], labels=[0, 1, 2, 3]).astype(int)
    
    # Age group
    df['age_group'] = pd.cut(df['Age'], bins=[-np.inf, 29.9, 44.9, 59.9, np.inf], labels=[0, 1, 2, 3]).astype(int)
    
    # Glucose-BMI interaction
    df['glucose_bmi_interaction'] = df['Glucose'] * df['BMI']
    
    # High pedigree
    df['high_pedigree'] = (df['DiabetesPedigreeFunction'] >= 0.527).astype(int)
    
    PIMA_FEATURES = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", 
        "BMI", "DiabetesPedigreeFunction", "Age", "glucose_category", 
        "bmi_category", "age_group", "glucose_bmi_interaction", "high_pedigree"
    ]
    
    X = df[PIMA_FEATURES]
    y = df["Outcome"]
    
    print(f"Features ({len(PIMA_FEATURES)}): {PIMA_FEATURES}")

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
    
    CONTINUOUS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "glucose_bmi_interaction", "Pregnancies"]
    PASSTHROUGH = [f for f in PIMA_FEATURES if f not in CONTINUOUS]
    
    preprocessor = ColumnTransformer([
        ("scale", StandardScaler(), CONTINUOUS),
        ("pass",  "passthrough",    PASSTHROUGH),
    ])
    
    pima_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        # k_neighbors=3 (not 5) is safer for small datasets (768 samples).
        # Lower k means less aggressive synthetic interpolation.
        ("smote", SMOTE(random_state=42, k_neighbors=3)),
        ("model", XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            # Regularization to reduce overfitting on this small dataset
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
        )),
    ])
    
    print("Fitting model...")
    pima_pipeline.fit(X_train, y_train)

    print("\n" + "=" * 60)
    print("STEP 5: Evaluation")
    print("=" * 60)
    
    y_pred = pima_pipeline.predict(X_test)
    y_prob = pima_pipeline.predict_proba(X_test)[:, 1]
    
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
    
    joblib.dump(pima_pipeline, "pima_model.pkl")
    joblib.dump(PIMA_FEATURES, "pima_features.pkl")
    
    print("[OK] Saved pima_model.pkl")
    print("[OK] Saved pima_features.pkl")
    
    plt.figure(figsize=(6, 4))
    plt.hist(y_prob[y_test == 0], bins=50, alpha=0.5, label='Class 0', density=True)
    plt.hist(y_prob[y_test == 1], bins=50, alpha=0.5, label='Class 1', density=True)
    plt.legend()
    plt.title("Predicted Probabilities Distribution (Pima)")
    plt.savefig("pima_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[OK] Saved pima_evaluation.png")

if __name__ == "__main__":
    main()