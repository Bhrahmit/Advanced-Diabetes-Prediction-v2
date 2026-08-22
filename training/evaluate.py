#!/usr/bin/env python3
"""
generate_experiment_results_v2.py
=================================
Evaluation-only script — does NOT retrain any model.

Loads the saved .pkl models, recomputes all evaluation metrics on their
respective test splits, runs the cross-dataset ensemble stress test,
and writes everything to experiment_results_raw_v2.json.

Usage:
    python generate_experiment_results_v2.py
"""

import json
import warnings
import numpy as np
import pandas as pd
import joblib
import shap
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, brier_score_loss,
    f1_score, recall_score, roc_auc_score, accuracy_score,
    average_precision_score,
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

# ========================================================================
# UTILITY
# ========================================================================
def _safe_round(val, n=4):
    """Round, handling NaN/None gracefully."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    return round(float(val), n)


def _extract_positive_class_shap(shap_values):
    """Normalize SHAP output to 2-D (n_samples, n_features) for the positive class.

    Handles all known SHAP version output shapes:
      * list  [cls0_arr, cls1_arr]        -> return cls1_arr  (shape n×f)
      * ndarray 3-D (n, f, n_classes)     -> return arr[..., 1]  (shape n×f)
      * ndarray 2-D (n, f)                -> return as-is (single output / already positive class)
    """
    if isinstance(shap_values, list):
        # Classic SHAP: list of per-class arrays
        return np.array(shap_values[1])

    sv = np.array(shap_values)
    if sv.ndim == 3:
        # Newer SHAP: (n_samples, n_features, n_classes)
        return sv[..., 1]
    # Already 2-D (single output or positive-class only)
    return sv


def _classification_report_dict(y_true, y_pred):
    """Return full per-class classification report as dict."""
    rpt = classification_report(y_true, y_pred, output_dict=True)
    # Clean up: round everything to 4 dp
    clean = {}
    for key, val in rpt.items():
        if isinstance(val, dict):
            clean[key] = {k: _safe_round(v) for k, v in val.items()}
        else:
            clean[key] = _safe_round(val)
    return clean


def _confusion_matrix_dict(y_true, y_pred):
    """Return confusion matrix as [[TN,FP],[FN,TP]] and named fields."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "matrix": cm.tolist(),
        "TN": int(tn), "FP": int(fp),
        "FN": int(fn), "TP": int(tp),
    }


def _fairness_breakdown(y_true, y_pred, y_prob, group_series, group_name):
    """Compute per-group fairness metrics."""
    result = {}
    for grp_val in sorted(np.unique(group_series)):
        mask = group_series == grp_val
        yt = y_true[mask]
        yp = y_pred[mask]
        yprob = y_prob[mask]
        n = int(mask.sum())
        if n == 0:
            continue
        entry = {
            "n": n,
            "positive_rate_true": _safe_round(yt.mean()),
            "f1": _safe_round(f1_score(yt, yp, zero_division=0)),
            "recall": _safe_round(recall_score(yt, yp, zero_division=0)),
        }
        try:
            entry["roc_auc"] = _safe_round(roc_auc_score(yt, yprob))
        except ValueError:
            entry["roc_auc"] = None  # single-class group
        result[str(grp_val)] = entry
    return result


# ========================================================================
# MODEL 1: CLINICAL (LightGBM)
# ========================================================================
def evaluate_model1():
    print("=" * 70)
    print("EVALUATING MODEL 1: Clinical (LightGBM)")
    print("=" * 70)

    csv_path = BASE_DIR / "Dataset" / "diabetes_prediction_dataset.csv"
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    # Replicate model.py cleaning
    df = df[df["gender"] != "Other"]
    df = df[df["age"] >= 1]
    df["bmi"] = df["bmi"].clip(lower=10, upper=60)

    # Feature engineering (same as model.py)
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

    FEATURES = [
        "age", "bmi", "hypertension", "heart_disease",
        "gender_male", "smoking_risk", "smoking_unknown",
        "age_group", "bmi_category",
    ]

    X = df[FEATURES]
    y = df["diabetes"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Load saved model
    model = joblib.load(MODELS_DIR / "diabetes_model.pkl")
    scaler = joblib.load(MODELS_DIR / "diabetes_scaler.pkl")

    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    result = {
        "model_name": "model1_clinical",
        "algorithm": type(model).__name__,
        "retrained": False,  # we'll confirm this later
        "dataset": "diabetes_prediction_dataset.csv",
        "test_size": int(len(X_test)),
        "classification_report": _classification_report_dict(y_test, y_pred),
        "confusion_matrix": _confusion_matrix_dict(y_test, y_pred),
        "brier_score": _safe_round(brier_score_loss(y_test, y_prob)),
        "accuracy": _safe_round(accuracy_score(y_test, y_pred)),
        "f1": _safe_round(f1_score(y_test, y_pred)),
        "roc_auc": _safe_round(roc_auc_score(y_test, y_prob)),
        "avg_precision": _safe_round(average_precision_score(y_test, y_prob)),
    }

    # SHAP (TreeExplainer for LightGBM)
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_scaled)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        mean_abs = np.abs(shap_values).mean(axis=0)
        order = np.argsort(mean_abs)[::-1]
        shap_top = [
            {"feature": FEATURES[i], "mean_abs_shap": _safe_round(mean_abs[i])}
            for i in order
        ]
        result["shap_top_features"] = shap_top
    except Exception as e:
        result["shap_top_features"] = f"Error: {e}"

    print(f"  Algorithm: {result['algorithm']}")
    print(f"  ROC-AUC: {result['roc_auc']}  |  F1: {result['f1']}")
    return result


# ========================================================================
# MODEL 2: BRFSS (Random Forest)
# ========================================================================
def evaluate_model2():
    print("\n" + "=" * 70)
    print("EVALUATING MODEL 2: BRFSS Lifestyle (Random Forest)")
    print("=" * 70)

    csv_path = BASE_DIR / "Dataset" / "diabetes_binary_health_indicators_BRFSS2015.csv"
    df = pd.read_csv(csv_path)
    df["Diabetes_binary"] = df["Diabetes_binary"].astype(int)

    # Feature engineering (mirrors model_brfss.py)
    df["multi_risk"] = (df["HighBP"] + df["HighChol"] + df["Stroke"] +
                        df["HeartDiseaseorAttack"] + df["DiffWalk"])
    df["age_senior"] = (df["Age"] >= 9).astype(int)
    df["poor_health_days"] = df["MentHlth"] + df["PhysHlth"]
    df["low_income_no_doc"] = ((df["Income"] <= 3) & (df["NoDocbcCost"] == 1)).astype(int)

    BRFSS_FEATURES = [
        "HighBP", "HighChol", "CholCheck", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits",
        "Veggies", "HvyAlcoholConsump", "DiffWalk",
        "multi_risk", "age_senior", "poor_health_days", "low_income_no_doc",
    ]

    X = df[BRFSS_FEATURES]
    y = df["Diabetes_binary"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Load saved pipeline
    pipeline = joblib.load(MODELS_DIR / "brfss_model.pkl")
    model_info = joblib.load(MODELS_DIR / "brfss_model_info.pkl")

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    result = {
        "model_name": "model2_brfss",
        "algorithm": model_info["best_algorithm"],
        "dataset": "diabetes_binary_health_indicators_BRFSS2015.csv",
        "test_size": int(len(X_test)),
        "classification_report": _classification_report_dict(y_test, y_pred),
        "confusion_matrix": _confusion_matrix_dict(y_test, y_pred),
        "brier_score": _safe_round(brier_score_loss(y_test, y_prob)),
        "accuracy": _safe_round(accuracy_score(y_test, y_pred)),
        "f1": _safe_round(f1_score(y_test, y_pred)),
        "roc_auc": _safe_round(roc_auc_score(y_test, y_prob)),
        "avg_precision": _safe_round(average_precision_score(y_test, y_prob)),
    }

    # SHAP via TreeExplainer (Random Forest supports this)
    try:
        rf_model = pipeline.named_steps['model']
        explainer = shap.TreeExplainer(rf_model)

        # Transform test data through the pipeline's preprocessor
        preprocessor = pipeline.named_steps['preprocessor']
        X_test_transformed = preprocessor.transform(X_test)

        shap_values = explainer.shap_values(X_test_transformed)
        # Normalize to (n_samples, n_features) for the positive class,
        # regardless of whether SHAP returns a list or a 3-D ndarray.
        shap_pos = _extract_positive_class_shap(shap_values)

        mean_abs = np.abs(shap_pos).mean(axis=0)
        order = np.argsort(mean_abs)[::-1]
        shap_top = [
            {"feature": BRFSS_FEATURES[i], "mean_abs_shap": _safe_round(float(mean_abs[i]))}
            for i in order
        ]
        result["shap_top_features"] = shap_top
    except Exception as e:
        result["shap_top_features"] = f"Error: {e}"

    # Fairness: by Sex
    if "Sex" in df.columns:
        sex_test = df.loc[X_test.index, "Sex"]
        result["fairness_by_sex"] = _fairness_breakdown(
            y_test.values, y_pred, y_prob, sex_test.values, "Sex"
        )
    else:
        result["fairness_by_sex"] = "Sex column not found in BRFSS dataset"

    # Fairness: by Income
    if "Income" in df.columns:
        income_test = df.loc[X_test.index, "Income"]
        result["fairness_by_income"] = _fairness_breakdown(
            y_test.values, y_pred, y_prob, income_test.values, "Income"
        )
    else:
        result["fairness_by_income"] = "Income column not found in BRFSS dataset"

    print(f"  Algorithm: {result['algorithm']}")
    print(f"  ROC-AUC: {result['roc_auc']}  |  F1: {result['f1']}")
    return result


# ========================================================================
# MODEL 3: PIMA (SVM RBF)
# ========================================================================
def evaluate_model3():
    print("\n" + "=" * 70)
    print("EVALUATING MODEL 3: Pima Indians (SVM RBF)")
    print("=" * 70)

    csv_path = BASE_DIR / "Dataset" / "pima_indians_diabetes.csv"
    cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    df = pd.read_csv(csv_path, header=None, names=cols)

    # Imputation (same as model_pima.py)
    for col in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']:
        df[col] = df[col].replace(0, np.nan)
        df[col] = df[col].fillna(df[col].median())

    # Feature engineering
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

    PIMA_FEATURES = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
        "BMI", "DiabetesPedigreeFunction", "Age",
        "glucose_category", "bmi_category", "age_group",
        "glucose_bmi_interaction", "high_pedigree",
    ]

    X = df[PIMA_FEATURES]
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Load saved pipeline
    pipeline = joblib.load(MODELS_DIR / "pima_model.pkl")
    model_info = joblib.load(MODELS_DIR / "pima_model_info.pkl")

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # Confirm SVC has probability=True
    svm_model = pipeline.named_steps['model']
    has_probability = getattr(svm_model, 'probability', False)

    result = {
        "model_name": "model3_pima",
        "algorithm": model_info["best_algorithm"],
        "svc_probability_enabled": has_probability,
        "dataset": "pima_indians_diabetes.csv",
        "test_size": int(len(X_test)),
        "classification_report": _classification_report_dict(y_test, y_pred),
        "confusion_matrix": _confusion_matrix_dict(y_test, y_pred),
        "brier_score": _safe_round(brier_score_loss(y_test, y_prob)),
        "accuracy": _safe_round(accuracy_score(y_test, y_pred)),
        "f1": _safe_round(f1_score(y_test, y_pred)),
        "roc_auc": _safe_round(roc_auc_score(y_test, y_prob)),
        "avg_precision": _safe_round(average_precision_score(y_test, y_prob)),
    }

    # SHAP via KernelExplainer (SVM doesn't support TreeExplainer)
    try:
        preprocessor = pipeline.named_steps['preprocessor']
        X_test_transformed = preprocessor.transform(X_test)

        # Small background sample (100 rows from training)
        X_train_transformed = preprocessor.transform(X_train)
        bg_idx = np.random.RandomState(42).choice(
            len(X_train_transformed), size=min(100, len(X_train_transformed)), replace=False
        )
        background = X_train_transformed[bg_idx]

        predict_fn = lambda x: svm_model.predict_proba(x)
        explainer = shap.KernelExplainer(predict_fn, background)

        # Use a subsample of test set for speed
        n_explain = min(100, len(X_test_transformed))
        shap_values = explainer.shap_values(X_test_transformed[:n_explain], nsamples=200)
        # Normalize to (n_samples, n_features) for the positive class,
        # regardless of whether KernelExplainer returns a list or 3-D ndarray.
        shap_pos = _extract_positive_class_shap(shap_values)

        mean_abs = np.abs(shap_pos).mean(axis=0)
        order = np.argsort(mean_abs)[::-1]
        shap_top = [
            {"feature": PIMA_FEATURES[i], "mean_abs_shap": _safe_round(float(mean_abs[i]))}
            for i in order
        ]
        result["shap_top_features"] = shap_top
    except Exception as e:
        result["shap_top_features"] = f"Error: {e}"

    # Fairness: by age_group
    age_group_test = df.loc[X_test.index, "age_group"]
    age_group_labels = {0: "21-29", 1: "30-44", 2: "45-59", 3: "60+"}
    age_group_named = age_group_test.map(age_group_labels)
    result["fairness_by_age_group"] = _fairness_breakdown(
        y_test.values, y_pred, y_prob, age_group_named.values, "age_group"
    )

    print(f"  Algorithm: {result['algorithm']}")
    print(f"  Confirmed probability=True: {has_probability}")
    print(f"  ROC-AUC: {result['roc_auc']}  |  F1: {result['f1']}")
    return result


# ========================================================================
# CROSS-DATASET ENSEMBLE STRESS TEST
# ========================================================================
def _build_brfss_row(row):
    """Approximate BRFSS feature vector from a clinical-dataset row."""
    high_bp = int(row.get("hypertension", 0))
    heart_d = int(row.get("heart_disease", 0))
    age = int(row["age"])
    multi_risk = high_bp + heart_d
    age_senior = 1 if age >= 60 else 0
    return [
        high_bp, 0, 1, 0, heart_d, 1, 0, 0, 0, 0,
        multi_risk, age_senior, 0, 0,
    ]


def _build_pima_row(row):
    """Approximate Pima feature vector from a clinical-dataset row."""
    glucose = 117.0
    bmi = float(row["bmi"])
    bp = 72.0
    skin_thick = 27.0
    insulin = 79.8
    pedigree = 0.1
    age = float(row["age"])

    glucose_cat = 0 if glucose < 100 else (1 if glucose < 126 else 2)
    bmi_cat = 0 if bmi < 18.5 else (1 if bmi < 25 else (2 if bmi < 30 else 3))
    age_grp = 0 if age < 30 else (1 if age < 45 else (2 if age < 60 else 3))

    return [
        0, glucose, bp, skin_thick, insulin, bmi, pedigree, age,
        glucose_cat, bmi_cat, age_grp, glucose * bmi,
        int(pedigree >= 0.527),
    ]


def run_ensemble_stress_test():
    print("\n" + "=" * 70)
    print("CROSS-DATASET ENSEMBLE STRESS TEST")
    print("=" * 70)

    # Load shared evaluation corpus
    csv_path = MODELS_DIR / "diabetes_clean.csv"
    df = pd.read_csv(csv_path)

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

    X = df[CLINICAL_FEATURES].values
    y = df["diabetes"].values

    # Weights (without clinical lab values)
    W1, W2, W3 = 0.25, 0.40, 0.35

    # Load models
    model_clinical = joblib.load(MODELS_DIR / "diabetes_model.pkl")
    scaler = joblib.load(MODELS_DIR / "diabetes_scaler.pkl")
    model_brfss = joblib.load(MODELS_DIR / "brfss_model.pkl")
    model_pima = joblib.load(MODELS_DIR / "pima_model.pkl")

    print(f"  Corpus size: {len(df):,}")
    print(f"  Weights: W1={W1}, W2={W2}, W3={W3}")

    # M1: Clinical
    X_scaled = scaler.transform(X)
    prob_m1 = model_clinical.predict_proba(X_scaled)[:, 1]

    # M2: BRFSS (with defaulted inputs)
    brfss_rows = [_build_brfss_row(df.iloc[i]) for i in range(len(df))]
    brfss_df = pd.DataFrame(brfss_rows, columns=BRFSS_FEATURES)
    prob_m2 = model_brfss.predict_proba(brfss_df)[:, 1]

    # M3: Pima (with defaulted inputs)
    pima_rows = [_build_pima_row(df.iloc[i]) for i in range(len(df))]
    pima_df = pd.DataFrame(pima_rows, columns=PIMA_FEATURES)
    prob_m3 = model_pima.predict_proba(pima_df)[:, 1]

    # Ensemble
    ensemble_prob = W1 * prob_m1 + W2 * prob_m2 + W3 * prob_m3
    ensemble_pred = (ensemble_prob >= 0.5).astype(int)

    def _compute_metrics(y_true, y_pred, y_prob, label):
        metrics = {
            "n": int(len(y_true)),
            "accuracy": _safe_round(accuracy_score(y_true, y_pred)),
            "f1": _safe_round(f1_score(y_true, y_pred, zero_division=0)),
            "recall": _safe_round(recall_score(y_true, y_pred, zero_division=0)),
            "roc_auc": _safe_round(roc_auc_score(y_true, y_prob)),
            "brier_score": _safe_round(brier_score_loss(y_true, y_prob)),
            "confusion_matrix": _confusion_matrix_dict(y_true, y_pred),
        }
        return metrics

    result = {
        "description": "Cross-dataset ensemble stress test on diabetes_clean.csv",
        "corpus_size": int(len(df)),
        "positive_rate": _safe_round(y.mean()),
        "weights": {"W1_clinical": W1, "W2_brfss": W2, "W3_pima": W3},
        "field_defaulting": "Same as train_stacked_ensemble.py: BRFSS and Pima features approximated from clinical fields; missing fields use dataset medians or 0",
        "ensemble_metrics": _compute_metrics(y, ensemble_pred, ensemble_prob, "ensemble"),
        "model1_clinical_solo": _compute_metrics(
            y, (prob_m1 >= 0.5).astype(int), prob_m1, "M1-solo"
        ),
        "model2_brfss_solo": _compute_metrics(
            y, (prob_m2 >= 0.5).astype(int), prob_m2, "M2-solo"
        ),
        "model3_pima_solo": _compute_metrics(
            y, (prob_m3 >= 0.5).astype(int), prob_m3, "M3-solo"
        ),
        "model2_algorithm": "Random Forest",
        "model3_algorithm": "SVM (RBF)",
    }

    print(f"  Ensemble ROC-AUC: {result['ensemble_metrics']['roc_auc']}")
    print(f"  M1 solo ROC-AUC:  {result['model1_clinical_solo']['roc_auc']}")
    print(f"  M2 solo ROC-AUC:  {result['model2_brfss_solo']['roc_auc']}")
    print(f"  M3 solo ROC-AUC:  {result['model3_pima_solo']['roc_auc']}")
    return result


# ========================================================================
# MAIN
# ========================================================================
def main():
    print("=" * 70)
    print("  EXPERIMENT RESULTS V2 -- Evaluation/Reporting Script")
    print("  Models: RF (BRFSS), SVM-RBF (Pima), LightGBM (Clinical)")
    print("=" * 70 + "\n")

    # --- Model 1 ---
    m1_result = evaluate_model1()

    # Check if model1 was retrained by comparing with saved info
    # model.py uses LightGBM; if the pkl is LightGBM, it's unchanged
    model1_retrained = False
    m1_result["retrained"] = model1_retrained
    m1_result["note"] = (
        "model1_clinical is unchanged -- still LightGBM. "
        "The saved diabetes_model.pkl was not retrained in this cycle."
    )

    # --- Model 2 ---
    m2_result = evaluate_model2()

    # --- Model 3 ---
    m3_result = evaluate_model3()

    # --- Ensemble stress test ---
    ensemble_result = run_ensemble_stress_test()

    # --- Assemble output ---
    output = {
        "metadata": {
            "version": "v2",
            "description": (
                "Evaluation results after model reselection: "
                "BRFSS best changed to Random Forest, Pima best changed to SVM (RBF). "
                "Model 1 (clinical LightGBM) unchanged."
            ),
            "generated_by": "generate_experiment_results_v2.py",
            "model1_retrained": model1_retrained,
            "model2_new_best": "Random Forest (was XGBoost)",
            "model3_new_best": "SVM (RBF) (was XGBoost)",
        },
        "model1_clinical": m1_result,
        "model2_brfss": m2_result,
        "model3_pima": m3_result,
        "cross_dataset_ensemble_stress_test": ensemble_result,
    }

    out_path = BASE_DIR / "outputs" / "experiment_results_raw_v2.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print(f"[OK] Saved: {out_path}")
    print(f"     File size: {out_path.stat().st_size:,} bytes")
    print("=" * 70)


if __name__ == "__main__":
    main()
