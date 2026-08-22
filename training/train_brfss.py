#!/usr/bin/env python3
"""
BRFSS 2015 Diabetes Lifestyle Model Training Script
Multi-Algorithm Comparison — auto-selects best model by ROC-AUC
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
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
CSV_PATH  = BASE_DIR / "Dataset" / "diabetes_binary_health_indicators_BRFSS2015.csv"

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
        ("smote",        SMOTE(random_state=42, k_neighbors=5)),
        ("model",        model),
    ])


def main():
    print("=" * 70)
    print("STEP 1: Loading Dataset")
    print("=" * 70)
    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        print(f"Error: {CSV_PATH} not found. Place the dataset in the Dataset/ folder.")
        return

    print(f"Loaded dataset with shape: {df.shape}")

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 2: Feature Engineering")
    print("=" * 70)
    # ------------------------------------------------------------------
    df["Diabetes_binary"] = df["Diabetes_binary"].astype(int)

    df["multi_risk"]         = (df["HighBP"] + df["HighChol"] + df["Stroke"] +
                                 df["HeartDiseaseorAttack"] + df["DiffWalk"])
    df["age_senior"]         = (df["Age"] >= 9).astype(int)
    df["poor_health_days"]   = df["MentHlth"] + df["PhysHlth"]
    df["low_income_no_doc"]  = ((df["Income"] <= 3) & (df["NoDocbcCost"] == 1)).astype(int)

    BRFSS_FEATURES_ORIGINAL  = [
        "HighBP", "HighChol", "CholCheck", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits",
        "Veggies", "HvyAlcoholConsump", "DiffWalk"
    ]
    BRFSS_FEATURES_ENGINEERED = [
        "multi_risk", "age_senior", "poor_health_days", "low_income_no_doc"
    ]
    BRFSS_ALL_FEATURES = BRFSS_FEATURES_ORIGINAL + BRFSS_FEATURES_ENGINEERED

    CONTINUOUS   = ["poor_health_days", "multi_risk"]
    PASSTHROUGH  = [f for f in BRFSS_ALL_FEATURES if f not in CONTINUOUS]

    X = df[BRFSS_ALL_FEATURES]
    y = df["Diabetes_binary"]

    print(f"Features ({len(BRFSS_ALL_FEATURES)}): {BRFSS_ALL_FEATURES}")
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

    # For slow algorithms (SVM, KNN) on this large dataset, use a 15k-row sample
    SAMPLE_SIZE = 15_000
    idx_sample  = np.random.RandomState(42).choice(len(X_train), size=min(SAMPLE_SIZE, len(X_train)), replace=False)
    X_train_sm  = X_train.iloc[idx_sample]
    y_train_sm  = y_train.iloc[idx_sample]
    print(f"Slow-algo sample size: {len(X_train_sm)}")

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 4: Defining Algorithms")
    print("=" * 70)
    # ------------------------------------------------------------------

    algorithms = {
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
            "sampled": False,
        },
        "Random Forest": {
            "model": RandomForestClassifier(n_estimators=200, max_depth=10,
                                             random_state=42, n_jobs=-1),
            "sampled": False,
        },
        "Gradient Boosting": {
            "model": GradientBoostingClassifier(n_estimators=150, max_depth=5,
                                                 learning_rate=0.05, random_state=42),
            "sampled": False,
        },
        "XGBoost": {
            "model": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                    eval_metric="logloss", random_state=42, n_jobs=-1),
            "sampled": False,
        },
        "LightGBM": {
            "model": LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                     random_state=42, n_jobs=-1, verbose=-1),
            "sampled": False,
        },
        "SVM (RBF)": {
            "model": SVC(kernel="rbf", probability=True, random_state=42, C=1.0),
            "sampled": True,   # uses sampled training set
        },
        "KNN": {
            "model": KNeighborsClassifier(n_neighbors=11, n_jobs=-1),
            "sampled": True,   # uses sampled training set
        },
        "AdaBoost": {
            "model": AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=3),
                n_estimators=150, learning_rate=0.1, random_state=42
            ),
            "sampled": False,
        },
    }

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 5: Training & Evaluating All Algorithms")
    print("=" * 70)
    # ------------------------------------------------------------------

    results      = []
    trained_pipes = {}

    header = f"{'Algorithm':<22} {'Accuracy':>9} {'F1':>8} {'ROC-AUC':>9} {'Avg Prec':>10} {'Train Set':>12}"
    print("\n" + header)
    print("-" * len(header))

    for name, cfg in algorithms.items():
        use_sampled   = cfg["sampled"]
        Xtr = X_train_sm if use_sampled else X_train
        ytr = y_train_sm if use_sampled else y_train
        train_label   = f"sample({len(Xtr)})" if use_sampled else f"full({len(Xtr)})"

        pipe = build_pipeline(cfg["model"], CONTINUOUS, PASSTHROUGH)

        try:
            pipe.fit(Xtr, ytr)
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]

            acc  = accuracy_score(y_test, y_pred)
            f1   = f1_score(y_test, y_pred)
            roc  = roc_auc_score(y_test, y_prob)
            ap   = average_precision_score(y_test, y_prob)

            results.append({
                "Algorithm":    name,
                "Accuracy":     round(acc,  4),
                "F1":           round(f1,   4),
                "ROC-AUC":      round(roc,  4),
                "Avg Precision":round(ap,   4),
                "Train Set":    train_label,
            })
            trained_pipes[name] = pipe

            print(f"{name:<22} {acc:>9.4f} {f1:>8.4f} {roc:>9.4f} {ap:>10.4f}  {train_label:>12}")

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
    print(f"          ROC-AUC = {best_row['ROC-AUC']:.4f}  |  F1 = {best_row['F1']:.4f}")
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

    joblib.dump(best_pipeline,     BASE_DIR / "models" / "brfss_model.pkl")
    joblib.dump(BRFSS_ALL_FEATURES, BASE_DIR / "models" / "brfss_features.pkl")
    joblib.dump({"best_algorithm": best_name, "metrics": best_row.to_dict()},
                BASE_DIR / "models" / "brfss_model_info.pkl")

    print(f"[OK] Saved models/brfss_model.pkl  ({best_name})")
    print("[OK] Saved models/brfss_features.pkl")
    print("[OK] Saved models/brfss_model_info.pkl")

    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 8: Comparison Chart")
    print("=" * 70)
    # ------------------------------------------------------------------

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("BRFSS Model — Algorithm Comparison", fontsize=15, fontweight="bold")

    colors = ["#2196F3" if n != best_name else "#4CAF50" for n in results_df["Algorithm"]]

    # ROC-AUC bar chart
    ax = axes[0]
    bars = ax.barh(results_df["Algorithm"], results_df["ROC-AUC"], color=colors)
    ax.set_xlabel("ROC-AUC", fontsize=12)
    ax.set_title("ROC-AUC Score", fontsize=13)
    ax.set_xlim(results_df["ROC-AUC"].min() - 0.02, 1.0)
    for bar, val in zip(bars, results_df["ROC-AUC"]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)
    ax.invert_yaxis()

    # F1 bar chart
    ax = axes[1]
    bars = ax.barh(results_df["Algorithm"], results_df["F1"], color=colors)
    ax.set_xlabel("F1 Score", fontsize=12)
    ax.set_title("F1 Score", fontsize=13)
    ax.set_xlim(results_df["F1"].min() - 0.02, 1.0)
    for bar, val in zip(bars, results_df["F1"]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(BASE_DIR / "outputs" / "brfss_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[OK] Saved outputs/brfss_comparison.png")

    # Probability distribution for winner
    y_prob_best = best_pipeline.predict_proba(X_test)[:, 1]
    plt.figure(figsize=(7, 4))
    plt.hist(y_prob_best[y_test == 0], bins=50, alpha=0.55, label="No Diabetes", density=True, color="#2196F3")
    plt.hist(y_prob_best[y_test == 1], bins=50, alpha=0.55, label="Diabetes",    density=True, color="#F44336")
    plt.xlabel("Predicted Probability")
    plt.ylabel("Density")
    plt.title(f"Predicted Probability Distribution — {best_name} (BRFSS)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(BASE_DIR / "outputs" / "brfss_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[OK] Saved outputs/brfss_evaluation.png")

    print("\n" + "=" * 70)
    print(f"Done! Best model: {best_name}  |  ROC-AUC: {best_row['ROC-AUC']:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()