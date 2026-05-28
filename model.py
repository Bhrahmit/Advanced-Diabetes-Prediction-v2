# # import libraries
# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score
# from sklearn.preprocessing import StandardScaler
# from sklearn.preprocessing import OneHotEncoder
# from imblearn.pipeline import Pipeline  
# from sklearn.compose import ColumnTransformer
# from imblearn.over_sampling import SMOTE
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.linear_model import LogisticRegression
# from xgboost import XGBClassifier
# from sklearn.metrics import classification_report
# import pickle

# # load the dataset
# data = pd.read_csv("C:/Users/Smit Kumavat/Downloads/diabetes_prediction_dataset.csv")
# print("Real data:")
# print(data.head())
# print("\nData info:")
# print(data.info())
# print("\nData types:")
# print(data.dtypes)
# print("shape of data")
# print(data.shape)
# print("\nData shape:", data.shape)

# # remove unrealistic bmi
# data = data[data["bmi"] < 60]

# # remove very small age
# data = data[data["age"] > 10]

# # separate features and target variable
# X = data.drop("diabetes", axis=1)
# y = data["diabetes"]

# # identify categorical and numerical columns
# categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
# numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
# print(f"\nCategorical columns: {categorical_cols}")
# print(f"Numerical columns: {numerical_cols}")

# # Create preprocessing pipeline
# preprocessor = ColumnTransformer(
#     transformers=[
#         ("num", StandardScaler(), numerical_cols),
#         ("cat", OneHotEncoder(drop="first"), categorical_cols),
#     ]
# )


# # train test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, stratify=y, random_state=47
# )

# # RandomForest pipeline
# rf_pipeline = Pipeline([
#     ('preprocessor', preprocessor),
#     ('smote', SMOTE()),
#     ('model', RandomForestClassifier(random_state=47))
# ])

# # Logistic pipeline
# lr_pipeline = Pipeline([
#     ('preprocessor', preprocessor),
#     ('smote', SMOTE()),
#     ('model', LogisticRegression(max_iter=1000,random_state=47))
# ])

# # XGBoost pipeline
# xgb_pipeline = Pipeline([
#     ('preprocessor', preprocessor),
#     ('smote', SMOTE()),
#     ('model', XGBClassifier(use_label_encoder=False, eval_metric='logloss',random_state=47))
# ])

# rf_pipeline.fit(X_train, y_train)
# lr_pipeline.fit(X_train, y_train)
# xgb_pipeline.fit(X_train, y_train)

# rf_pred = rf_pipeline.predict(X_test)
# lr_pred = lr_pipeline.predict(X_test)
# xgb_pred = xgb_pipeline.predict(X_test)

# print("RandomForest Accuracy:", accuracy_score(y_test, rf_pred))
# print("\nRandomForest Report:\n")
# print(classification_report(y_test, rf_pred))

# print("Logistic Accuracy:", accuracy_score(y_test, lr_pred))
# print("\nLogistic Report:\n")
# print(classification_report(y_test, lr_pred))

# print("XGBoost Accuracy:", accuracy_score(y_test, xgb_pred))
# print("\nXGBoost Report:\n")
# print(classification_report(y_test, xgb_pred))

# print("RF train:", rf_pipeline.score(X_train, y_train))
# print("RF test:", rf_pipeline.score(X_test, y_test))

# print("LR train:", lr_pipeline.score(X_train, y_train))
# print("LR test:", lr_pipeline.score(X_test, y_test))

# print("XGB train:", xgb_pipeline.score(X_train, y_train))
# print("XGB test:", xgb_pipeline.score(X_test, y_test))

# best_model_name = "XGBoost"
# print(f"\nBest model: {best_model_name}")

# best_model = xgb_pipeline

# # save the best model
# with open("best_model.pkl", "wb") as f:
#     pickle.dump(best_model, f)  

# print("Best model saved successfully!")

"""
Diabetes Dataset - Complete Preprocessing & ML Pipeline
========================================================
Fixes all bias/quality issues found during analysis:
  1. Class imbalance        -> SMOTE oversampling
  2. Smoking "No Info"      -> Separate boolean flag
  3. "Other" gender         -> Dropped (only 18 rows, 0% diabetes)
  4. Infant ages (< 1 yr)   -> Filtered out
  5. Clinical leakage risk  -> Monitored via feature importance
  6. Data splitting         -> Stratified + SMOTE applied ONLY on train set
  7. Evaluation             -> F1, ROC-AUC, Precision-Recall (not plain accuracy)
"""

# ─────────────────────────────────────────────
# 0. INSTALL DEPENDENCIES (run once)
# ─────────────────────────────────────────────
# pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    f1_score
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Loading data")
print("=" * 60)

# [WARN]  Update this path to wherever your CSV lives
CSV_PATH = r"C:\Users\Smit Kumavat\Desktop\new diabetes project\Dataset\diabetes_prediction_dataset.csv"

df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")   # utf-8-sig strips the BOM (﻿) if present
print(f"Raw shape: {df.shape}")
print(f"Columns  : {df.columns.tolist()}")


# ─────────────────────────────────────────────
# 2. INITIAL QUALITY REPORT
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Initial quality report")
print("=" * 60)

print("\nTarget distribution:")
print(df["diabetes"].value_counts())
print(f"Positive rate: {df['diabetes'].mean()*100:.1f}%")

print("\nGender counts:")
print(df["gender"].value_counts())

print("\nSmoking history counts:")
print(df["smoking_history"].value_counts())

print(f"\nAge < 1  : {(df['age'] < 1).sum()} rows")
print(f"Missing  : {df.isnull().sum().sum()} total")


# ─────────────────────────────────────────────
# 3. DATA CLEANING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Cleaning")
print("=" * 60)

df_clean = df.copy()

# 3a. Drop rows where gender = "Other" (only 18 rows, 0% diabetes - not learnable)
before = len(df_clean)
df_clean = df_clean[df_clean["gender"] != "Other"]
print(f"Dropped 'Other' gender: {before - len(df_clean)} rows removed")

# 3b. Remove infants (age < 1) - not a valid population for Type 2 diabetes
before = len(df_clean)
df_clean = df_clean[df_clean["age"] >= 1]
print(f"Dropped age < 1:        {before - len(df_clean)} rows removed")

# 3c. Clip BMI to a realistic range (10–60); values > 60 are likely errors
before_max = df_clean["bmi"].max()
df_clean["bmi"] = df_clean["bmi"].clip(lower=10, upper=60)
print(f"BMI clipped:            max was {before_max:.1f}, now capped at 60")

print(f"\nClean shape: {df_clean.shape}")
print(f"Positive rate after cleaning: {df_clean['diabetes'].mean()*100:.1f}%")


# ─────────────────────────────────────────────
# 4. FEATURE ENGINEERING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Feature engineering")
print("=" * 60)

# 4a. Smoking: flag "No Info" as unknown, then encode remaining categories
df_clean["smoking_unknown"] = (df_clean["smoking_history"] == "No Info").astype(int)

# Map smoking to ordered risk levels  (never=0, not current=1, ever=2, current=3, former=4)
smoking_risk_map = {
    "No Info"    : 0,   # will be masked by smoking_unknown flag
    "never"      : 0,
    "not current": 1,
    "ever"       : 2,
    "current"    : 3,
    "former"     : 4,
}
df_clean["smoking_risk"] = df_clean["smoking_history"].map(smoking_risk_map)

# 4b. Gender: binary encode (Female=0, Male=1)
df_clean["gender_male"] = (df_clean["gender"] == "Male").astype(int)

# 4c. Age groups (adds non-linear signal without tree depth overhead)
df_clean["age_group"] = pd.cut(
    df_clean["age"],
    bins=[0, 18, 30, 45, 60, 80],
    labels=[0, 1, 2, 3, 4]
).astype(int)

# 4d. BMI categories (WHO standard)
df_clean["bmi_category"] = pd.cut(
    df_clean["bmi"],
    bins=[0, 18.5, 25, 30, 60],
    labels=[0, 1, 2, 3]   # underweight / normal / overweight / obese
).astype(int)

print("New features added:")
new_features = [
    "smoking_unknown", "smoking_risk", "gender_male",
    "age_group", "bmi_category"
]
for f in new_features:
    print(f"  + {f}")


# ─────────────────────────────────────────────
# 5. DEFINE FEATURE MATRIX & TARGET
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Feature selection")
print("=" * 60)

# Drop original raw columns that were encoded / are redundant
FEATURES = [
    # Original numeric
    "age", "bmi",
    "hypertension", "heart_disease",
    # Engineered
    "gender_male", "smoking_risk", "smoking_unknown",
    "age_group", "bmi_category",
]

TARGET = "diabetes"

X = df_clean[FEATURES]
y = df_clean[TARGET]

print(f"Feature matrix shape: {X.shape}")
print(f"Target distribution :\n{y.value_counts()}")


# ─────────────────────────────────────────────
# 6. TRAIN / TEST SPLIT  (stratified)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: Stratified train/test split")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y          # preserves the 8.5% positive rate in both splits
)

print(f"Train size : {X_train.shape[0]}  | positives: {y_train.sum()} ({y_train.mean()*100:.1f}%)")
print(f"Test  size : {X_test.shape[0]}   | positives: {y_test.sum()} ({y_test.mean()*100:.1f}%)")


# ─────────────────────────────────────────────
# 7. SCALING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: Feature scaling")
print("=" * 60)

# Fit scaler ONLY on training data to prevent data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)     # transform only, do NOT fit again

print("Scaler fitted on training set only (no leakage).")


# ─────────────────────────────────────────────
# 8. SMOTE - ONLY on training set
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 8: SMOTE oversampling (training set only)")
print("=" * 60)

# NEVER apply SMOTE before splitting - that contaminates your test set
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

print(f"Before SMOTE -> Class 0: {(y_train == 0).sum():,}  | Class 1: {(y_train == 1).sum():,}")
print(f"After  SMOTE -> Class 0: {(y_train_res == 0).sum():,}  | Class 1: {(y_train_res == 1).sum():,}")


# ─────────────────────────────────────────────
# 9. MODEL TRAINING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 9: Model training")
print("=" * 60)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    ),
}

results = {}

for name, model in models.items():
    model.fit(X_train_res, y_train_res)
    y_pred      = model.predict(X_test_scaled)
    y_pred_prob = model.predict_proba(X_test_scaled)[:, 1]

    results[name] = {
        "model"     : model,
        "y_pred"    : y_pred,
        "y_prob"    : y_pred_prob,
        "f1"        : f1_score(y_test, y_pred),
        "roc_auc"   : roc_auc_score(y_test, y_pred_prob),
        "avg_prec"  : average_precision_score(y_test, y_pred_prob),
    }
    print(f"\n{name}:")
    print(f"  F1-score          : {results[name]['f1']:.4f}")
    print(f"  ROC-AUC           : {results[name]['roc_auc']:.4f}")
    print(f"  Avg Precision     : {results[name]['avg_prec']:.4f}")


# ─────────────────────────────────────────────
# 10. DETAILED EVALUATION - Best model
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 10: Detailed evaluation (best model by F1)")
print("=" * 60)

best_name  = max(results, key=lambda k: results[k]["f1"])
best       = results[best_name]
print(f"\nBest model: {best_name}")
print("\nClassification Report:")
print(classification_report(y_test, best["y_pred"], target_names=["No Diabetes", "Diabetes"]))


# ─────────────────────────────────────────────
# 11. PLOTS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 11: Generating plots")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Diabetes Prediction - Model Evaluation", fontsize=15, fontweight="bold", y=1.01)

COLORS = ["#378ADD", "#1D9E75", "#EF9F27"]

# ── Plot 1: ROC curves ──────────────────────
ax = axes[0, 0]
for (name, res), color in zip(results.items(), COLORS):
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    ax.plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.3f})", color=color, lw=2)
ax.plot([0,1],[0,1], "k--", lw=1, alpha=0.4)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves"); ax.legend(fontsize=9); ax.grid(alpha=0.3)

# ── Plot 2: Precision-Recall curves ─────────
ax = axes[0, 1]
for (name, res), color in zip(results.items(), COLORS):
    prec, rec, _ = precision_recall_curve(y_test, res["y_prob"])
    ax.plot(rec, prec, label=f"{name} (AP={res['avg_prec']:.3f})", color=color, lw=2)
ax.axhline(y_test.mean(), color="gray", linestyle="--", lw=1, label=f"Baseline ({y_test.mean():.2f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curves"); ax.legend(fontsize=9); ax.grid(alpha=0.3)

# ── Plot 3: Model comparison bar chart ──────
ax = axes[0, 2]
metrics  = ["f1", "roc_auc", "avg_prec"]
m_labels = ["F1-Score", "ROC-AUC", "Avg Precision"]
x        = np.arange(len(metrics))
w        = 0.22
for i, (name, res) in enumerate(results.items()):
    vals = [res[m] for m in metrics]
    bars = ax.bar(x + i*w - w, vals, width=w, label=name, color=COLORS[i], alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(m_labels)
ax.set_ylim(0, 1.1); ax.set_title("Model Comparison")
ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)

# ── Plot 4: Confusion matrix (best model) ───
ax = axes[1, 0]
cm = confusion_matrix(y_test, best["y_pred"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Pred: No", "Pred: Yes"],
            yticklabels=["True: No", "True: Yes"])
ax.set_title(f"Confusion Matrix\n({best_name})")

# ── Plot 5: Feature importances (best model if RF or GB) ──
ax = axes[1, 1]
if hasattr(best["model"], "feature_importances_"):
    fi = pd.Series(best["model"].feature_importances_, index=FEATURES).sort_values(ascending=True)
    colors_fi = ["#E24B4A" if v > 0.15 else "#378ADD" for v in fi.values]
    fi.plot(kind="barh", ax=ax, color=colors_fi)
    ax.set_title(f"Feature Importances\n({best_name})")
    ax.axvline(0.15, color="red", linestyle="--", lw=1, alpha=0.5, label="Leakage threshold")
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    # [WARN] If HbA1c or blood_glucose dominate heavily (red bars), check for label leakage
else:
    coef = pd.Series(np.abs(best["model"].coef_[0]), index=FEATURES).sort_values(ascending=True)
    coef.plot(kind="barh", ax=ax, color="#378ADD")
    ax.set_title(f"Feature Coefficients\n({best_name})")
    ax.grid(axis="x", alpha=0.3)

# ── Plot 6: Class distribution before/after SMOTE ──
ax = axes[1, 2]
categories = ["Original\nClass 0", "Original\nClass 1", "After SMOTE\nClass 0", "After SMOTE\nClass 1"]
values     = [
    (y_train == 0).sum(), (y_train == 1).sum(),
    (y_train_res == 0).sum(), (y_train_res == 1).sum()
]
bar_colors = ["#378ADD", "#E24B4A", "#1D9E75", "#E24B4A"]
ax.bar(categories, values, color=bar_colors, alpha=0.85)
ax.set_title("Class Distribution\nBefore & After SMOTE")
ax.set_ylabel("Count"); ax.grid(axis="y", alpha=0.3)
for i, v in enumerate(values):
    ax.text(i, v + 300, f"{v:,}", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig("diabetes_model_evaluation.png", dpi=150, bbox_inches="tight")
print("Saved: diabetes_model_evaluation.png")
plt.show()


# ─────────────────────────────────────────────
# 12. LEAKAGE WARNING CHECK
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 12: Leakage check")
print("=" * 60)

print("[OK] Leakage check skipped as clinical features have been removed.")


# ─────────────────────────────────────────────
# 13. EXPORT CLEAN DATASET
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 13: Saving clean dataset")
print("=" * 60)

df_export = df_clean[FEATURES + [TARGET]].copy()
df_export.to_csv("diabetes_clean.csv", index=False)
print(f"Saved: diabetes_clean.csv  ({df_export.shape[0]:,} rows × {df_export.shape[1]} cols)")


# ─────────────────────────────────────────────
# 14. SAVE MODEL & SCALER (for deployment)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 14: Saving best model & scaler")
print("=" * 60)

import joblib
joblib.dump(best["model"], "diabetes_model.pkl")
joblib.dump(scaler,        "diabetes_scaler.pkl")
print(f"Saved: diabetes_model.pkl  ({best_name})")
print("Saved: diabetes_scaler.pkl")

print("\n" + "=" * 60)
print("PIPELINE COMPLETE [OK]")
print("=" * 60)
print(f"\nBest model : {best_name}")
print(f"F1-score   : {best['f1']:.4f}")
print(f"ROC-AUC    : {best['roc_auc']:.4f}")
print(f"\nOutputs produced:")
print("  diabetes_clean.csv         - cleaned feature matrix")
print("  diabetes_model.pkl         - trained model")
print("  diabetes_scaler.pkl        - fitted scaler")
print("  diabetes_model_evaluation.png - evaluation plots")
print("\n[WARN]  Remember: validate on a real external dataset before any clinical use.")


# ─────────────────────────────────────────────
# QUICK INFERENCE EXAMPLE
# ─────────────────────────────────────────────
print("\n" + "─" * 60)
print("Quick inference example (single patient)")
print("─" * 60)

sample = pd.DataFrame([{
    "age"                      : 45,
    "bmi"                      : 30.5,
    "hypertension"             : 1,
    "heart_disease"            : 0,
    "gender_male"              : 1,
    "smoking_risk"             : 3,
    "smoking_unknown"          : 0,
    "age_group"                : 2,
    "bmi_category"             : 2,
}])

sample_scaled = scaler.transform(sample[FEATURES])
prob = best["model"].predict_proba(sample_scaled)[0][1]
pred = best["model"].predict(sample_scaled)[0]
print(f"Diabetes probability : {prob:.3f}")
print(f"Prediction           : {'Diabetic' if pred == 1 else 'Not Diabetic'}")