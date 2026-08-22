#!/usr/bin/env python3
"""
Pima Indians Diabetes Biometric Model Training Script
Multi-Algorithm Comparison — auto-selects best model by ROC-AUC
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    f1_score, roc_auc_score, average_precision_score,
    accuracy_score, classification_report
)
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path

BASE_DIR  = Path(__file__).resolve().parent.parent
CSV_PATH  = BASE_DIR / "Dataset" / "pima_indians_diabetes.csv"

# ------------------------------------------------------------------
# Helper: build a full pipeline for a given model
# ------------------------------------------------------------------
def build_pipeline(model, continuous_cols, passthrough_cols):
    preprocessor = ColumnTransformer([
        ("scale", StandardScaler(), continuous_cols),
        ("pass",  "passthrough",    passthrough_cols),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        # k_neighbors=3 is safer for small datasets
        ("smote",        SMOTE(random_state=42, k_neighbors=3)),
        ("model",        model),
    ])


def main():
    print("=" * 70)
    print("STEP 1: Loading Dataset")
    print("=" * 70)
    try:
        cols = ['Pregnancies','Glucose','BloodPressure','SkinThickness',
                'Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']
        df = pd.read_csv(CSV_PATH, header=None, names=cols)
    except FileNotFoundError:
        print(f"Error: {CSV_PATH} not found. Place the dataset in the Dataset/ folder.")
        return

    print(f"Loaded dataset with shape: {df.shape}")

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 2: Imputation & Feature Engineering")
    print("=" * 70)
    # ------------------------------------------------------------------

    # Replace physiologically impossible zeros with NaN, then median-impute
    cols_to_impute = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
    for col in cols_to_impute:
        df[col] = df[col].replace(0, np.nan)
        df[col] = df[col].fillna(df[col].median())

    # Engineered features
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
    df['high_pedigree']           = (df['DiabetesPedigreeFunction'] >= 0.527).astype(int)

    PIMA_FEATURES = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
        "BMI", "DiabetesPedigreeFunction", "Age",
        "glucose_category", "bmi_category", "age_group",
        "glucose_bmi_interaction", "high_pedigree"
    ]

    CONTINUOUS  = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI",
                   "DiabetesPedigreeFunction","Age","glucose_bmi_interaction","Pregnancies"]
    PASSTHROUGH = [f for f in PIMA_FEATURES if f not in CONTINUOUS]

    X = df[PIMA_FEATURES]
    y = df["Outcome"]

    print(f"Features ({len(PIMA_FEATURES)}): {PIMA_FEATURES}")
    print(f"Class distribution — 0: {(y==0).sum()}  |  1: {(y==1).sum()}")

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 3: Stratified Train/Test Split")
    print("=" * 70)
    # ------------------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 4: Defining Algorithms")
    print("=" * 70)
    # ------------------------------------------------------------------

    algorithms = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, C=0.1
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05,
            eval_metric="logloss", random_state=42, n_jobs=-1,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05,
            random_state=42, n_jobs=-1, verbose=-1,
            reg_alpha=0.1, reg_lambda=1.0
        ),
        "SVM (RBF)": SVC(
            kernel="rbf", probability=True, random_state=42, C=1.0
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=7, n_jobs=-1
        ),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2),
            n_estimators=150, learning_rate=0.05, random_state=42
        ),
    }

    print(f"Algorithms to compare: {list(algorithms.keys())}")

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 5: Training & Evaluating All Algorithms")
    print("=" * 70)
    # ------------------------------------------------------------------

    results       = []
    trained_pipes = {}

    header = f"{'Algorithm':<22} {'Accuracy':>9} {'F1':>8} {'ROC-AUC':>9} {'Avg Prec':>10} {'CV-AUC (5fold)':>15}"
    print("\n" + header)
    print("-" * len(header))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in algorithms.items():
        pipe = build_pipeline(model, CONTINUOUS, PASSTHROUGH)

        try:
            # Fit on full training set
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]

            acc = accuracy_score(y_test, y_pred)
            f1  = f1_score(y_test, y_pred)
            roc = roc_auc_score(y_test, y_prob)
            ap  = average_precision_score(y_test, y_prob)

            # 5-fold cross-validation ROC-AUC on training data for robustness
            cv_scores = cross_val_score(pipe, X_train, y_train,
                                        cv=cv, scoring="roc_auc", n_jobs=-1)
            cv_mean   = cv_scores.mean()
            cv_std    = cv_scores.std()

            results.append({
                "Algorithm":    name,
                "Accuracy":     round(acc,    4),
                "F1":           round(f1,     4),
                "ROC-AUC":      round(roc,    4),
                "Avg Precision":round(ap,     4),
                "CV-AUC Mean":  round(cv_mean,4),
                "CV-AUC Std":   round(cv_std, 4),
            })
            trained_pipes[name] = pipe

            cv_str = f"{cv_mean:.4f} ± {cv_std:.4f}"
            print(f"{name:<22} {acc:>9.4f} {f1:>8.4f} {roc:>9.4f} {ap:>10.4f}  {cv_str:>15}")

        except Exception as e:
            print(f"{name:<22}  ERROR: {e}")

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 6: Selecting Best Algorithm")
    print("=" * 70)
    # ------------------------------------------------------------------

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)

    print("\nFinal Ranking (sorted by ROC-AUC):")
    print(results_df.to_string(index=True))

    best_row  = results_df.iloc[0]
    best_name = best_row["Algorithm"]

    print(f"\n{'='*70}")
    print(f"  [BEST]  BEST ALGORITHM: {best_name}")
    print(f"          ROC-AUC = {best_row['ROC-AUC']:.4f}  |  F1 = {best_row['F1']:.4f}  |  CV-AUC = {best_row['CV-AUC Mean']:.4f}")
    print(f"{'='*70}")

    best_pipeline = trained_pipes[best_name]

    # Detailed report for the winner
    y_pred_best = best_pipeline.predict(X_test)
    print(f"\nClassification Report — {best_name}:")
    print(classification_report(y_test, y_pred_best))

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 7: Save Best Model & Features")
    print("=" * 70)
    # ------------------------------------------------------------------

    joblib.dump(best_pipeline,   BASE_DIR / "models" / "pima_model.pkl")
    joblib.dump(PIMA_FEATURES,   BASE_DIR / "models" / "pima_features.pkl")
    joblib.dump({
        "best_algorithm": best_name,
        "metrics":        best_row.to_dict()
    }, BASE_DIR / "models" / "pima_model_info.pkl")

    print(f"[OK] Saved models/pima_model.pkl  ({best_name})")
    print("[OK] Saved models/pima_features.pkl")
    print("[OK] Saved models/pima_model_info.pkl")

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 8: Comparison Charts")
    print("=" * 70)
    # ------------------------------------------------------------------

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Pima Indians Model — Algorithm Comparison", fontsize=15, fontweight="bold")

    colors = ["#2196F3" if n != best_name else "#4CAF50" for n in results_df["Algorithm"]]

    # ROC-AUC bar chart
    ax = axes[0]
    bars = ax.barh(results_df["Algorithm"], results_df["ROC-AUC"], color=colors)
    ax.set_xlabel("ROC-AUC", fontsize=12)
    ax.set_title("ROC-AUC (Test Set)", fontsize=13)
    ax.set_xlim(results_df["ROC-AUC"].min() - 0.03, 1.0)
    for bar, val in zip(bars, results_df["ROC-AUC"]):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)
    ax.invert_yaxis()

    # F1 bar chart
    ax = axes[1]
    bars = ax.barh(results_df["Algorithm"], results_df["F1"], color=colors)
    ax.set_xlabel("F1 Score", fontsize=12)
    ax.set_title("F1 Score (Test Set)", fontsize=13)
    ax.set_xlim(results_df["F1"].min() - 0.03, 1.0)
    for bar, val in zip(bars, results_df["F1"]):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)
    ax.invert_yaxis()

    # CV-AUC bar chart with error bars
    ax = axes[2]
    bars = ax.barh(results_df["Algorithm"], results_df["CV-AUC Mean"], color=colors,
                   xerr=results_df["CV-AUC Std"], capsize=4,
                   error_kw={"elinewidth": 1.5, "ecolor": "#555"})
    ax.set_xlabel("CV ROC-AUC (mean ± std)", fontsize=12)
    ax.set_title("5-Fold Cross-Validation AUC", fontsize=13)
    ax.set_xlim(results_df["CV-AUC Mean"].min() - 0.05, 1.0)
    for bar, val in zip(bars, results_df["CV-AUC Mean"]):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)
    ax.invert_yaxis()

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor="#4CAF50", label="Best Algorithm"),
                       Patch(facecolor="#2196F3", label="Other Algorithms")]
    fig.legend(handles=legend_elements, loc="lower center", ncol=2, fontsize=11,
               bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    plt.savefig(BASE_DIR / "outputs" / "pima_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[OK] Saved outputs/pima_comparison.png")

    # Probability distribution for winner
    y_prob_best = best_pipeline.predict_proba(X_test)[:, 1]
    plt.figure(figsize=(7, 4))
    plt.hist(y_prob_best[y_test == 0], bins=30, alpha=0.55, label="No Diabetes", density=True, color="#2196F3")
    plt.hist(y_prob_best[y_test == 1], bins=30, alpha=0.55, label="Diabetes",    density=True, color="#F44336")
    plt.xlabel("Predicted Probability")
    plt.ylabel("Density")
    plt.title(f"Predicted Probability Distribution — {best_name} (Pima)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(BASE_DIR / "outputs" / "pima_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[OK] Saved outputs/pima_evaluation.png")

    print("\n" + "=" * 70)
    print(f"Done! Best model: {best_name}  |  ROC-AUC: {best_row['ROC-AUC']:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()