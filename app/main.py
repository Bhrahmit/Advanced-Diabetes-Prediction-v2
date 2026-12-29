from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse, Response
from app.schemas import UserInput
import joblib
import logging
import traceback
import os
import warnings
import shap
import lime
import lime.lime_tabular
import numpy as np
import pandas as pd
from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from app.pdf_report import generate_pdf_report
from app.chatbot import ChatRequest, handle_chat
import io
from dotenv import load_dotenv

# ── Suppress noisy-but-harmless third-party warnings ────────────────────────
# sklearn warns when a fitted-with-names model receives a plain numpy array.
# This happens inside SHAP/LIME which always pass numpy internally — safe to ignore.
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
)
# LightGBM SHAP output format change warning — already handled in code.
warnings.filterwarnings(
    "ignore",
    message="LightGBM binary classifier with TreeExplainer shap values output has changed",
    category=UserWarning,
)

load_dotenv()   # loads .env from the project root

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

BASE_DIR     = Path(__file__).resolve().parent.parent   # project root
MODELS_DIR   = BASE_DIR / "models"
MODEL_PATH   = MODELS_DIR / "diabetes_model.pkl"
SCALER_PATH  = MODELS_DIR / "diabetes_scaler.pkl"

app = FastAPI()

# ── Feature list (must match model.py exactly) ────────────────────────────
FEATURES = [
    "age", "bmi",
    "hypertension", "heart_disease",
    "gender_male", "smoking_risk", "smoking_unknown",
    "age_group", "bmi_category",
]

# Smoking map uses lowercase canonical keys (matching UserInput.normalise_smoking)
SMOKING_RISK_MAP = {
    "no info": 0, "never": 0,
    "not current": 1, "ever": 2, "current": 3, "former": 4,
}

# ── 3-Model Ensemble Weights ──────────────────────────────────────────────
# Weights sum to 1.0 in each scenario.
# When clinical lab values (HbA1c + glucose) are provided, Model 1 dominates.
# When they are absent, Models 2 & 3 (lifestyle + Pima biometrics) compensate.
#
#                         M1 (clinical)  M2 (BRFSS)  M3 (Pima)
W1_WITH_CLINICAL    = 0.40  # │ HbA1c+glucose   0.40        0.35        0.25
W2_WITH_CLINICAL    = 0.35  # │ provided
W3_WITH_CLINICAL    = 0.25  # │
#
W1_WITHOUT_CLINICAL = 0.25  # │ HbA1c+glucose   0.25        0.40        0.35
W2_WITHOUT_CLINICAL = 0.40  # │ missing
W3_WITHOUT_CLINICAL = 0.35  # │

# ── Confidence-Weighted Ensemble (alternative to fixed weights) ───────────
# Set to True to use the confidence-weighted scheme instead of fixed weights.
# When False, the original fixed-weight / stacked-meta-model path is used.
USE_CONFIDENCE_WEIGHTING = False

# Required-field counts per model (used for coverage ratio calculation)
_M1_TOTAL_FIELDS = 9    # age, bmi, hypertension, heart_disease, gender_male,
                         # smoking_risk, smoking_unknown, age_group, bmi_category
_M2_TOTAL_FIELDS = 14   # HighBP, HighChol, CholCheck, Stroke, HeartDiseaseorAttack,
                         # PhysActivity, Fruits, Veggies, HvyAlcoholConsump, DiffWalk,
                         # multi_risk, age_senior, poor_health_days, low_income_no_doc
_M3_TOTAL_FIELDS = 13   # Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
                         # BMI, DiabetesPedigreeFunction, Age, glucose_category,
                         # bmi_category, age_group, glucose_bmi_interaction, high_pedigree


def confidence_weighted_ensemble(prob_m1, prob_m2, prob_m3,
                                  m1_field_coverage, m2_field_coverage, m3_field_coverage):
    """
    Continuous, confidence-conditioned weighting scheme.

    Each model's effective weight = base_weight × field_coverage × confidence

    Parameters:
      prob_m1/m2/m3           : predicted probability (float)
      m1/m2/m3_field_coverage : fraction [0,1] of that model's features that
                                were actually provided (not defaulted)

    The confidence score = 2 * |prob - 0.5|
      - A model predicting 0.05 or 0.95 is confident → score ≈ 1.0
      - A model stuck near 0.50 (uncertain/uninformed) → score ≈ 0.0

    Weights are re-normalized to sum to 1.0.
    """
    # Confidence: how far each model's probability is from 0.5
    conf1 = 2.0 * abs(prob_m1 - 0.5)
    conf2 = 2.0 * abs(prob_m2 - 0.5)
    conf3 = 2.0 * abs(prob_m3 - 0.5)

    # Small floor prevents a model from being completely zeroed out
    eps = 0.05
    ew1 = m1_field_coverage * (conf1 + eps)
    ew2 = m2_field_coverage * (conf2 + eps)
    ew3 = m3_field_coverage * (conf3 + eps)

    total = ew1 + ew2 + ew3
    if total < 1e-10:
        total = 1e-10

    w1 = ew1 / total
    w2 = ew2 / total
    w3 = ew3 / total

    return w1 * prob_m1 + w2 * prob_m2 + w3 * prob_m3, (w1, w2, w3)


def _compute_field_coverage(data) -> tuple:
    """Count how many of each model's required fields were actually provided
    (not left at their default/None value) and return coverage fractions."""

    # M1: age & bmi always provided (from height/weight). Others may be defaulted.
    m1_provided = 2  # age, bmi always present
    if data.hypertension and data.hypertension != 0:
        m1_provided += 1
    if data.heart_disease and data.heart_disease != 0:
        m1_provided += 1
    # gender is always provided (required field)
    m1_provided += 1  # gender_male
    if data.smoking_history != "no info":
        m1_provided += 2  # smoking_risk + smoking_unknown both become informative
    # age_group and bmi_category are derived from age/bmi — always available
    m1_provided += 2

    # M2: BRFSS lifestyle fields
    m2_provided = 0
    if data.HighBP:       m2_provided += 1
    if data.HighChol:     m2_provided += 1
    if data.CholCheck is not None: m2_provided += 1
    if data.Stroke:       m2_provided += 1
    if data.HeartDiseaseorAttack: m2_provided += 1
    if data.PhysActivity is not None: m2_provided += 1
    if data.Fruits:       m2_provided += 1
    if data.Veggies:      m2_provided += 1
    if data.HvyAlcoholConsump: m2_provided += 1
    if data.DiffWalk:     m2_provided += 1
    # Derived: multi_risk, age_senior always computable; poor_health_days from user input
    m2_provided += 2  # multi_risk, age_senior
    if data.mental_health_days or data.physical_health_days:
        m2_provided += 1
    if data.low_income_no_doc:
        m2_provided += 1

    # M3: Pima biometric fields
    m3_provided = 2  # BMI + Age always present
    if data.blood_glucose_level is not None:
        m3_provided += 1  # Glucose
    if data.blood_pressure is not None:
        m3_provided += 1
    if data.insulin is not None:
        m3_provided += 1
    # Pregnancies and SkinThickness are never collected → always defaulted
    # DiabetesPedigreeFunction computed from family history flags
    if (data.parent_with_diabetes or data.sibling_with_diabetes or
        data.grandparent_with_diabetes or data.two_or_more_relatives):
        m3_provided += 1
    # Derived features from Glucose/BMI/Age
    m3_provided += 4  # glucose_category, bmi_category, age_group, glucose_bmi_interaction
    if data.blood_glucose_level is not None:
        pass  # glucose_category already better → already counted
    # high_pedigree derived from pedigree
    m3_provided += 1

    return (
        min(m1_provided / _M1_TOTAL_FIELDS, 1.0),
        min(m2_provided / _M2_TOTAL_FIELDS, 1.0),
        min(m3_provided / _M3_TOTAL_FIELDS, 1.0),
    )

# ── Load Model 1: Clinical (diabetes_prediction_dataset) ─────────────────
model  = None
scaler = None
try:
    model  = joblib.load(MODEL_PATH)
    print("[OK] Model 1 (clinical) loaded")
except Exception as e:
    print(f"[ERROR] Failed to load Model 1: {e}")
    traceback.print_exc()

try:
    scaler = joblib.load(SCALER_PATH)
    print("[OK] Scaler loaded")
except Exception as e:
    print(f"[ERROR] Failed to load scaler: {e}")
    traceback.print_exc()

# ── Load Model 2: BRFSS Lifestyle ────────────────────────────────────────
BRFSS_MODEL_PATH    = MODELS_DIR / "brfss_model.pkl"
BRFSS_FEATURES_PATH = MODELS_DIR / "brfss_features.pkl"

model_brfss    = None
brfss_features = None
try:
    model_brfss    = joblib.load(BRFSS_MODEL_PATH)
    brfss_features = joblib.load(BRFSS_FEATURES_PATH)
    print("[OK] Model 2 (BRFSS lifestyle) loaded")
except Exception as e:
    print(f"[WARN] Model 2 not found (run model_brfss.py first): {e}")

# ── Load Model 3: Pima Indians ───────────────────────────────────────────
PIMA_MODEL_PATH    = MODELS_DIR / "pima_model.pkl"
PIMA_FEATURES_PATH = MODELS_DIR / "pima_features.pkl"

model_pima    = None
pima_features = None
try:
    model_pima    = joblib.load(PIMA_MODEL_PATH)
    pima_features = joblib.load(PIMA_FEATURES_PATH)
    print("[OK] Model 3 (Pima biometric) loaded")
except Exception as e:
    print(f"[WARN] Model 3 not found (run model_pima.py first): {e}")

# ── Load Stacked Meta-Model ──────────────────────────────────────────────
META_MODEL_PATH = MODELS_DIR / "stacked_meta_model.pkl"
meta_model = None
try:
    meta_model = joblib.load(META_MODEL_PATH)
    print(f"[OK] Stacked meta-model loaded (replaces fixed weights)")
except Exception as e:
    print(f"[WARN] Stacked meta-model not found (using fixed weights fallback): {e}")

# ── Load LIME background data ────────────────────────────────────────────
lime_explainer = None
try:
    clean_csv_path = MODELS_DIR / "diabetes_clean.csv"
    if clean_csv_path.exists():
        _bg_data = pd.read_csv(clean_csv_path)
        lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=_bg_data[FEATURES].values,
            feature_names=FEATURES,
            class_names=['No Diabetes', 'Diabetes'],
            mode='classification',
            random_state=42,
        )
        print(f"[OK] LIME explainer ready ({len(_bg_data)} background samples)")
except Exception as e:
    print(f"[WARN] LIME explainer failed to init: {e}")
    traceback.print_exc()

# ── Build SHAP explainers for ALL 3 models at startup ────────────────────
shap_explainer = None
try:
    shap_explainer = shap.TreeExplainer(model)
    print(f"[OK] SHAP explainer (Model 1 – Clinical) ready. Features: {FEATURES}")
except Exception as e:
    print(f"[WARN] SHAP explainer (Model 1) failed to init: {e}")
    traceback.print_exc()

shap_explainer_brfss = None
try:
    if model_brfss is not None:
        # Extract the XGBClassifier from the imblearn Pipeline
        xgb_brfss = model_brfss.named_steps['model']
        shap_explainer_brfss = shap.TreeExplainer(xgb_brfss)
        print(f"[OK] SHAP explainer (Model 2 – BRFSS) ready.")
except Exception as e:
    print(f"[WARN] SHAP explainer (Model 2) failed to init: {e}")
    traceback.print_exc()

shap_explainer_pima = None
try:
    if model_pima is not None:
        # SVM does not support TreeExplainer — use KernelExplainer (model-agnostic).
        # Build a small background dataset from Pima dataset medians to keep startup fast.
        _pima_bg = pd.DataFrame([{
            "Pregnancies": 3.0, "Glucose": 117.0, "BloodPressure": 72.0,
            "SkinThickness": 23.0, "Insulin": 79.8, "BMI": 32.0,
            "DiabetesPedigreeFunction": 0.372, "Age": 29.0,
            "glucose_category": 1, "bmi_category": 3,
            "age_group": 0, "glucose_bmi_interaction": 117.0 * 32.0,
            "high_pedigree": 0,
        }] * 50)  # 50-row constant background — lightweight but valid
        preprocessor_pima_bg = model_pima.named_steps['preprocessor']
        _pima_bg_transformed = preprocessor_pima_bg.transform(_pima_bg)
        _pima_predict_fn = lambda x: model_pima.named_steps['model'].predict_proba(x)
        shap_explainer_pima = shap.KernelExplainer(_pima_predict_fn, _pima_bg_transformed)
        print(f"[OK] SHAP explainer (Model 3 – Pima) ready (KernelExplainer for SVM).")
except Exception as e:
    print(f"[WARN] SHAP explainer (Model 3) failed to init: {e}")
    traceback.print_exc()

# ── Feature display config for all models ─────────────────────────────────
DISPLAY_NAMES_M1 = {
    "age": "Age", "hypertension": "Hypertension", "heart_disease": "Heart Disease",
    "bmi": "BMI", "gender_male": "Gender",
    "smoking_risk": "Smoking History", "smoking_unknown": "Smoking Unknown",
    "age_group": "Age Group", "bmi_category": "BMI Category",
}

DISPLAY_NAMES_BRFSS = {
    "HighBP": "High Blood Pressure", "HighChol": "High Cholesterol",
    "CholCheck": "Cholesterol Check", "Stroke": "Stroke History",
    "HeartDiseaseorAttack": "Heart Disease/Attack", "PhysActivity": "Physical Activity",
    "Fruits": "Fruit Consumption", "Veggies": "Vegetable Consumption",
    "HvyAlcoholConsump": "Heavy Alcohol", "DiffWalk": "Difficulty Walking",
    "multi_risk": "Multi-Risk Score", "age_senior": "Senior Age",
    "poor_health_days": "Poor Health Days", "low_income_no_doc": "Low Income / No Doctor",
}

DISPLAY_NAMES_PIMA = {
    "Pregnancies": "Pregnancies", "Glucose": "Blood Glucose",
    "BloodPressure": "Blood Pressure", "SkinThickness": "Skin Thickness",
    "Insulin": "Insulin Level", "BMI": "BMI",
    "DiabetesPedigreeFunction": "Family Pedigree", "Age": "Age",
    "glucose_category": "Glucose Category", "bmi_category": "BMI Category",
    "age_group": "Age Group", "glucose_bmi_interaction": "Glucose × BMI",
    "high_pedigree": "High Pedigree Flag",
}

BRFSS_FEATURE_LIST = [
    "HighBP", "HighChol", "CholCheck", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits",
    "Veggies", "HvyAlcoholConsump", "DiffWalk",
    "multi_risk", "age_senior", "poor_health_days", "low_income_no_doc",
]

PIMA_FEATURE_LIST = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
    "BMI", "DiabetesPedigreeFunction", "Age", "glucose_category",
    "bmi_category", "age_group", "glucose_bmi_interaction", "high_pedigree",
]

# ── Features to EXCLUDE from SHAP display (models still use them internally) ─
SHAP_EXCLUDE_M1 = {"age", "bmi", "heart_disease", "smoking_unknown", "age_group", "bmi_category"}
SHAP_EXCLUDE_BRFSS = {"multi_risk", "age_senior"}
SHAP_EXCLUDE_PIMA = {"Pregnancies", "SkinThickness", "Insulin", "glucose_bmi_interaction", "high_pedigree"}


def _build_shap_list(features, shap_vals, display_names, value_labels, model_source, exclude=None):
    """Build a list of SHAP dicts from feature names, SHAP values, and display info.
    Features in the `exclude` set are filtered out of the output."""
    exclude = exclude or set()
    pairs = [(f, v) for f, v in zip(features, shap_vals) if f not in exclude]
    items = sorted(pairs, key=lambda x: abs(x[1]), reverse=True)
    max_abs = max(abs(v) for _, v in items) if items else 1.0
    result = []
    for feat, sv_val in items:
        result.append({
            "feature":      display_names.get(feat, feat),
            "value":        value_labels.get(feat, ""),
            "shap_value":   round(float(sv_val), 4),
            "abs_shap":     round(abs(float(sv_val)), 4),
            "direction":    "positive" if sv_val > 0 else "negative",
            "bar_pct":      round(abs(float(sv_val)) / max_abs * 100, 1),
            "model_source": model_source,
        })
    return result


def engineer_features(data: UserInput, bmi: float) -> pd.DataFrame:
    """Apply the same feature engineering as model.py."""
    age = float(data.age)  # single assignment (removed duplicate)

    smoking_history = data.smoking_history          # already normalised by UserInput validator
    smoking_unknown = 1 if smoking_history == "no info" else 0
    smoking_risk    = SMOKING_RISK_MAP.get(smoking_history, 0)
    gender_male     = 1 if data.gender == "Male" else 0

    # Age group (matches model.py bins: 0-18, 18-30, 30-45, 45-60, 60-80)
    if age <= 18:
        age_group = 0
    elif age <= 30:
        age_group = 1
    elif age <= 45:
        age_group = 2
    elif age <= 60:
        age_group = 3
    else:
        age_group = 4

    # BMI category (WHO: underweight/normal/overweight/obese)
    if bmi <= 18.5:
        bmi_category = 0
    elif bmi <= 25:
        bmi_category = 1
    elif bmi <= 30:
        bmi_category = 2
    else:
        bmi_category = 3

    row = {
        "age":                        age,
        "bmi":                        bmi,
        "hypertension":               int(data.hypertension) if data.hypertension else 0,
        "heart_disease":              int(data.heart_disease) if data.heart_disease else 0,
        "gender_male":                gender_male,
        "smoking_risk":               smoking_risk,
        "smoking_unknown":            smoking_unknown,
        "age_group":                  age_group,
        "bmi_category":               bmi_category,
    }
    return pd.DataFrame([row])[FEATURES]

def engineer_features_brfss(data: UserInput) -> pd.DataFrame:
    """Build the 14-feature BRFSS lifestyle feature vector from UserInput."""
    high_bp              = int(data.HighBP or 0)
    high_chol            = int(data.HighChol or 0)
    chol_check           = int(data.CholCheck if data.CholCheck is not None else 1)
    stroke               = int(data.Stroke or 0)
    heart_disease_attack = int(data.HeartDiseaseorAttack or 0)
    phys_activity        = int(data.PhysActivity if data.PhysActivity is not None else 1)
    fruits               = int(data.Fruits or 0)
    veggies              = int(data.Veggies or 0)
    hvy_alcohol          = int(data.HvyAlcoholConsump or 0)
    diff_walk            = int(data.DiffWalk or 0)

    # Engineered features
    multi_risk = high_bp + high_chol + stroke + heart_disease_attack + diff_walk
    age        = int(data.age)
    age_senior = 1 if age >= 60 else 0

    # Use real user-provided values instead of always defaulting to 0
    # (fixes the training/inference distribution mismatch — Change #6)
    poor_health_days  = int((data.mental_health_days or 0) + (data.physical_health_days or 0))
    low_income_no_doc = int(data.low_income_no_doc or 0)

    row = {
        "HighBP":               high_bp,
        "HighChol":             high_chol,
        "CholCheck":            chol_check,
        "Stroke":               stroke,
        "HeartDiseaseorAttack": heart_disease_attack,
        "PhysActivity":         phys_activity,
        "Fruits":               fruits,
        "Veggies":              veggies,
        "HvyAlcoholConsump":    hvy_alcohol,
        "DiffWalk":             diff_walk,
        "multi_risk":           multi_risk,
        "age_senior":           age_senior,
        "poor_health_days":     poor_health_days,
        "low_income_no_doc":    low_income_no_doc,
    }
    return pd.DataFrame([row])


def compute_pedigree(data) -> float:
    score = 0.1  # baseline (no known family history)
    if getattr(data, 'parent_with_diabetes', 0):       score += 0.40
    if getattr(data, 'sibling_with_diabetes', 0):      score += 0.30
    if getattr(data, 'grandparent_with_diabetes', 0):  score += 0.15
    if getattr(data, 'two_or_more_relatives', 0):      score += 0.20
    return min(round(score, 3), 2.42)  # cap at dataset max

def engineer_features_pima(data: UserInput) -> pd.DataFrame:
    """
    Build the 13-feature Pima Indians feature vector from UserInput.

    Fields NOT collected from the user are imputed with dataset medians:
      - Pregnancies   → 0       (not asked; not required from user)
      - SkinThickness → 27.0    (dataset median after zero-imputation)
    Glucose maps from blood_glucose_level (117.0 as safe default).
    BloodPressure maps from blood_pressure (72.0 as safe default).
    Insulin maps from insulin (79.8 as safe default).
    BMI is derived from UserInput height/weight.
    DiabetesPedigreeFunction is computed from family history.
    """
    pregnancies = 0
    glucose     = float(data.blood_glucose_level) if data.blood_glucose_level else 117.0
    bmi         = round(data.weight / (data.height ** 2), 2)
    bp          = float(data.blood_pressure) if data.blood_pressure else 72.0
    skin_thick  = 27.0    # dataset median (zero-imputed)
    insulin     = float(data.insulin) if data.insulin else 79.8
    pedigree    = compute_pedigree(data)
    age         = float(data.age)

    # Engineered features — must mirror model_pima.py exactly
    if glucose < 100:
        glucose_category = 0
    elif glucose < 126:
        glucose_category = 1
    else:
        glucose_category = 2

    if bmi < 18.5:
        bmi_category = 0
    elif bmi < 25:
        bmi_category = 1
    elif bmi < 30:
        bmi_category = 2
    else:
        bmi_category = 3

    if age < 30:
        age_group = 0
    elif age < 45:
        age_group = 1
    elif age < 60:
        age_group = 2
    else:
        age_group = 3

    row = {
        "Pregnancies":              pregnancies,
        "Glucose":                  glucose,
        "BloodPressure":            bp,
        "SkinThickness":            skin_thick,
        "Insulin":                  insulin,
        "BMI":                      bmi,
        "DiabetesPedigreeFunction": pedigree,
        "Age":                      age,
        "glucose_category":         glucose_category,
        "bmi_category":             bmi_category,
        "age_group":                age_group,
        "glucose_bmi_interaction":  glucose * bmi,
        "high_pedigree":            1 if pedigree >= 0.527 else 0,
    }
    return pd.DataFrame([row])


# ── CORS: do NOT combine allow_origins=["*"] with allow_credentials=True ─
# That combination is rejected by all modern browsers (CORS spec).
# Set ALLOWED_ORIGINS in your .env for production; defaults to localhost dev.
_ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Plan generator ────────────────────────────────────────────────────────
def generate_plan(data: UserInput, bmi: float, probability: float) -> dict:
    """
    Generate a fully personalised diet + exercise plan based on the user's
    actual health inputs and the predicted diabetes probability.
    """
    age             = int(data.age)
    glucose         = data.blood_glucose_level or 100.0
    hba1c           = data.HbA1c_level or 5.5
    hypertension    = bool(data.hypertension)
    heart_disease   = bool(data.heart_disease)
    smoking         = data.smoking_history
    risk_pct        = probability

    phys_active      = bool(data.PhysActivity) if hasattr(data, "PhysActivity") else True
    eats_fruits      = bool(data.Fruits) if hasattr(data, "Fruits") else False
    eats_veggies     = bool(data.Veggies) if hasattr(data, "Veggies") else False
    heavy_alcohol    = bool(data.HvyAlcoholConsump) if hasattr(data, "HvyAlcoholConsump") else False
    parental_history = bool(data.parental_diabetes) if hasattr(data, "parental_diabetes") else False
    high_sugar       = bool(data.high_sugar_diet) if hasattr(data, "high_sugar_diet") else False
    high_stress      = bool(data.high_stress) if hasattr(data, "high_stress") else False

    # ── Risk tier ────────────────────────────────────────────────────────
    if risk_pct >= 60:
        risk_tier = "high"
    elif risk_pct >= 30:
        risk_tier = "moderate"
    else:
        risk_tier = "low"

    # ── BMI category ─────────────────────────────────────────────────────
    if bmi < 18.5:
        bmi_cat = "underweight"
    elif bmi < 25:
        bmi_cat = "normal"
    elif bmi < 30:
        bmi_cat = "overweight"
    else:
        bmi_cat = "obese"

    # ── Age group ────────────────────────────────────────────────────────
    if age < 30:
        age_group = "young"
    elif age < 50:
        age_group = "middle"
    else:
        age_group = "senior"

    # ═══════════════════════════════════════════════════════
    #  DIET PLAN
    # ═══════════════════════════════════════════════════════

    # --- Headline & summary ---
    if risk_tier == "high":
        diet_headline = "Diabetes-Control Diet"
        diet_summary  = (
            "Your results suggest a high risk. This plan focuses on tightly managing "
            "blood sugar through low-glycaemic foods, portion control, and meal timing."
        )
    elif risk_tier == "moderate":
        diet_headline = "Blood Sugar Balancing Diet"
        diet_summary  = (
            "Your risk is moderate. This plan helps stabilise blood sugar levels, "
            "reduce inflammation, and prevent progression toward diabetes."
        )
    else:
        diet_headline = "Preventive Healthy Eating Plan"
        diet_summary  = (
            "Your risk is low — great news! This plan helps you stay that way through "
            "balanced, nutrient-rich eating habits."
        )

    # --- Foods to eat ---
    eat = []

    # Core recommendations for everyone
    eat.append({"icon": "🥦", "item": "Non-starchy vegetables",
                "reason": "Broccoli, spinach, cauliflower, and peppers are low in carbs and high in fibre — they fill you up without spiking blood sugar."})
    eat.append({"icon": "🐟", "item": "Fatty fish (salmon, sardines, mackerel)",
                "reason": "Rich in omega-3s which reduce inflammation and support heart and metabolic health."})
    eat.append({"icon": "🫘", "item": "Lentils and legumes",
                "reason": "High in protein and soluble fibre, they slow digestion and keep glucose levels steady."})
    eat.append({"icon": "🥚", "item": "Eggs",
                "reason": "Excellent protein source that keeps you full and has minimal impact on blood sugar."})
    eat.append({"icon": "🫐", "item": "Berries (blueberries, strawberries)",
                "reason": "Lower glycaemic than most fruits, packed with antioxidants that improve insulin sensitivity."})
    eat.append({"icon": "🥑", "item": "Avocado",
                "reason": "Healthy monounsaturated fats slow sugar absorption and keep you satiated longer."})
    eat.append({"icon": "🌰", "item": "Nuts and seeds (almonds, chia, flax)",
                "reason": "Healthy fats and magnesium help regulate blood sugar and reduce insulin resistance."})
    eat.append({"icon": "💧", "item": "Water and herbal teas",
                "reason": "Staying hydrated helps kidneys flush excess glucose. Aim for 8–10 glasses daily."})

    if not eats_fruits:
        eat.append({
            "icon": "🍎",
            "item": "Add 1 serving of low-GI fruit daily",
            "reason": "You reported not eating fruit regularly. Berries, apples, and pears have low glycaemic impact and provide antioxidants that protect against diabetes complications."
        })

    if not eats_veggies:
        eat.append({
            "icon": "🥦",
            "item": "Add non-starchy vegetables to every meal",
            "reason": "You reported low vegetable intake. This is a critical gap — vegetables are your best tool for blood sugar control without medication."
        })

    if parental_history:
        eat.append({
            "icon": "🧬",
            "item": "Prioritise anti-inflammatory foods",
            "reason": "With a family history of diabetes, your genetic risk is higher. Anti-inflammatory foods (turmeric, leafy greens, fatty fish) help offset this significantly."
        })

    # High glucose or high HbA1c extras
    if glucose > 126 or hba1c > 6.5:
        eat.append({"icon": "🌾", "item": "Steel-cut oats (small portions)",
                    "reason": "Lower glycaemic index than rolled oats. Keeps energy stable without big sugar spikes. Limit to ½ cup cooked."})
        eat.append({"icon": "🥗", "item": "Apple cider vinegar (1 tbsp before meals)",
                    "reason": "Studies show it can lower post-meal blood glucose by improving insulin sensitivity."})

    # Overweight / obese extras
    if bmi_cat in ("overweight", "obese"):
        eat.append({"icon": "🥬", "item": "High-volume, low-calorie salads",
                    "reason": "Eating a large salad before your main meal reduces overall calorie intake while filling your stomach."})

    # Heart disease or hypertension extras
    if hypertension or heart_disease:
        eat.append({"icon": "🍌", "item": "Potassium-rich foods (banana, sweet potato)",
                    "reason": "Potassium counters sodium and helps lower blood pressure naturally."})
        eat.append({"icon": "🫐", "item": "Dark berries and beetroot",
                    "reason": "Rich in nitrates and flavonoids that support blood vessel health and reduce pressure."})

    # Senior extras
    if age_group == "senior":
        eat.append({"icon": "🥛", "item": "Low-fat dairy or fortified plant milk",
                    "reason": "Calcium and Vitamin D are critical over 50 for bone health. Choose unsweetened varieties."})

    # --- Foods to avoid ---
    avoid = []
    avoid.append({"icon": "🥤", "item": "Sugary drinks (sodas, juices, energy drinks)",
                  "reason": "Liquid sugar is absorbed instantly, causing immediate blood glucose spikes — the worst offenders."})
    avoid.append({"icon": "🍞", "item": "White bread, white rice, and refined pasta",
                  "reason": "Stripped of fibre, these are rapidly digested into sugar. Swap for wholegrain versions."})
    avoid.append({"icon": "🍰", "item": "Sweets, cakes, biscuits, and pastries",
                  "reason": "High in sugar and refined flour — a double blow for blood glucose control."})
    avoid.append({"icon": "🍟", "item": "Deep-fried and ultra-processed foods",
                  "reason": "Trans fats and excess sodium cause inflammation and insulin resistance over time."})

    if heavy_alcohol:
        avoid.append({
            "icon": "🍺",
            "item": "Alcohol — immediate priority to reduce",
            "reason": "Heavy alcohol consumption significantly raises blood glucose and damages the pancreas over time. This is a high-priority change for you."
        })

    if high_sugar:
        avoid.append({
            "icon": "🍬",
            "item": "Added sugar and sugary snacks",
            "reason": "Based on your reported diet, reducing added sugar is the single highest-impact change you can make right now."
        })

    if hypertension:
        avoid.append({"icon": "🧂", "item": "Salt and high-sodium foods",
                      "reason": "Sodium raises blood pressure. Limit to under 1,500 mg/day. Watch out for canned soups and processed meats."})

    if heart_disease:
        avoid.append({"icon": "🥩", "item": "Red and processed meats",
                      "reason": "Linked to increased cardiovascular risk. Limit red meat to once a week; avoid processed meats entirely."})

    if smoking != "never":
        avoid.append({"icon": "🍺", "item": "Alcohol",
                      "reason": "Alcohol combined with smoking significantly increases metabolic stress. Best avoided entirely during this period."})
    else:
        avoid.append({"icon": "🍺", "item": "Alcohol (limit strictly)",
                      "reason": "Alcohol can cause unpredictable blood glucose swings and adds empty calories."})

    # --- Meal timing tips ---
    meal_tips = [
        {"icon": "⏰", "tip": "Eat at consistent times each day", "detail": "Regular meal timing regulates your body's insulin response cycle and prevents large glucose swings."},
        {"icon": "🍽️", "tip": "Never skip breakfast", "detail": "Skipping breakfast can cause overeating later and significant post-meal glucose spikes."},
        {"icon": "🥄", "tip": "Eat smaller, more frequent meals", "detail": "5–6 smaller meals instead of 3 large ones keeps blood sugar more stable throughout the day."},
        {"icon": "🚶", "tip": "Walk 10 minutes after each meal", "detail": "Even a short walk immediately after eating can lower post-meal blood glucose by up to 22%."},
    ]

    if risk_tier == "high":
        meal_tips.append({"icon": "📏", "tip": "Use the Plate Method",
                          "detail": "Fill ½ your plate with non-starchy veggies, ¼ with lean protein, ¼ with complex carbs. No guesswork needed."})

    # ═══════════════════════════════════════════════════════
    #  EXERCISE PLAN
    # ═══════════════════════════════════════════════════════

    if risk_tier == "high":
        exercise_headline = "Therapeutic Exercise Plan"
        exercise_summary  = (
            "Exercise is medicine for diabetes. This structured plan uses the types of "
            "movement clinically proven to lower blood glucose and improve insulin sensitivity."
        )
    elif risk_tier == "moderate":
        exercise_headline = "Active Prevention Plan"
        exercise_summary  = (
            "Consistent movement is one of the most powerful tools to reverse moderate diabetes risk. "
            "This plan builds sustainable habits progressively."
        )
    else:
        exercise_headline = "Healthy Lifestyle Activity Plan"
        exercise_summary  = (
            "You're in a good place! This plan helps you stay active, maintain healthy weight, "
            "and keep your metabolism sharp for the long term."
        )

    # --- Weekly schedule ---
    weekly = []

    # Base intensity on risk and age
    if age_group == "senior" or heart_disease:
        intensity = "low-moderate"
        cardio_duration = "20–30 min"
        strength_note = "Light resistance bands or bodyweight only"
    elif bmi_cat == "obese" or risk_tier == "high":
        intensity = "moderate"
        cardio_duration = "30–45 min"
        strength_note = "Moderate weights, focus on form"
    else:
        intensity = "moderate-vigorous"
        cardio_duration = "30–45 min"
        strength_note = "Free weights or machines"

    weekly.append({
        "day": "Monday",
        "type": "Cardio",
        "icon": "🚶",
        "activity": "Brisk Walking or Cycling" if age_group == "senior" else "Brisk Walking / Light Jog",
        "duration": cardio_duration,
        "benefit": "Cardio immediately uses glucose from the bloodstream, lowering blood sugar levels within minutes.",
        "intensity": intensity,
    })
    weekly.append({
        "day": "Tuesday",
        "type": "Strength",
        "icon": "💪",
        "activity": "Full Body Resistance Training",
        "duration": "30–40 min",
        "benefit": "Muscle acts as a glucose sponge. More muscle mass = better long-term blood sugar control.",
        "intensity": intensity,
        "note": strength_note,
    })
    weekly.append({
        "day": "Wednesday",
        "type": "Recovery",
        "icon": "🧘",
        "activity": "Yoga or Gentle Stretching",
        "duration": "25–30 min",
        "benefit": "Reduces cortisol (stress hormone) which raises blood glucose when elevated chronically.",
        "intensity": "low",
    })
    weekly.append({
        "day": "Thursday",
        "type": "Cardio",
        "icon": "🏊" if not heart_disease else "🚶",
        "activity": "Swimming or Water Aerobics" if not heart_disease else "Flat-surface Walking",
        "duration": cardio_duration,
        "benefit": "Low-impact cardio that protects joints while delivering excellent metabolic benefits.",
        "intensity": intensity,
    })
    weekly.append({
        "day": "Friday",
        "type": "Strength",
        "icon": "🏋️",
        "activity": "Upper Body + Core Focus",
        "duration": "30–40 min",
        "benefit": "Core strength improves posture and reduces fatigue, while upper-body muscles improve insulin uptake.",
        "intensity": intensity,
        "note": strength_note,
    })
    weekly.append({
        "day": "Saturday",
        "type": "Active Rest",
        "icon": "🌳",
        "activity": "Outdoor Walk, Light Hiking, or Dancing",
        "duration": "40–60 min",
        "benefit": "Active leisure keeps you moving without feeling like exercise — consistency over intensity.",
        "intensity": "low-moderate",
    })
    weekly.append({
        "day": "Sunday",
        "type": "Rest",
        "icon": "😴",
        "activity": "Full Rest + Recovery",
        "duration": "—",
        "benefit": "Rest is when muscles repair and adapt. Quality sleep also regulates hunger hormones and blood sugar.",
        "intensity": "rest",
    })

    # --- Key exercise tips ---
    exercise_tips = [
        {"icon": "📉", "tip": "Check blood sugar before and after exercise",
         "detail": "Aim to exercise when glucose is between 100–250 mg/dL. Below 100, have a small snack first."},
        {"icon": "💦", "tip": "Stay hydrated during exercise",
         "detail": "Dehydration concentrates blood glucose. Drink water before, during, and after every session."},
        {"icon": "🕐", "tip": "Best time to exercise: 1–2 hours after a meal",
         "detail": "Post-meal blood sugar is naturally elevated — exercise at this time for maximum glucose-lowering effect."},
        {"icon": "📈", "tip": "Start slow and build up",
         "detail": "Even 10 minutes of walking 3 times a day is clinically effective. Gradually increase as you build fitness."},
    ]

    if not phys_active:
        exercise_tips.insert(0, {
            "icon": "🚶",
            "tip": "Start with just 10 minutes of walking per day",
            "detail": "You reported low physical activity. Even 10 minutes daily reduces diabetes risk by 14%. Start small — consistency matters far more than intensity."
        })

    if high_stress:
        exercise_tips.append({
            "icon": "🧘",
            "tip": "Stress management is non-negotiable for blood sugar",
            "detail": "You reported high stress. Cortisol (the stress hormone) directly raises blood glucose. Add 10 minutes of deep breathing or meditation daily — it measurably lowers HbA1c over time."
        })

    if smoking in ("current", "former"):
        exercise_tips.append({"icon": "🚭", "tip": "Quitting smoking dramatically improves exercise capacity",
                               "detail": "Within 2 weeks of quitting, lung capacity improves noticeably, making cardio much easier."})

    if heart_disease or hypertension:
        exercise_tips.append({"icon": "❤️", "tip": "Always warm up and cool down for 5 minutes",
                               "detail": "Sudden intense exercise raises blood pressure sharply. Gradual transitions protect your heart."})

    return {
        "diet": {
            "headline":   diet_headline,
            "summary":    diet_summary,
            "eat":        eat,
            "avoid":      avoid,
            "meal_tips":  meal_tips,
        },
        "exercise": {
            "headline":      exercise_headline,
            "summary":       exercise_summary,
            "weekly":        weekly,
            "tips":          exercise_tips,
        },
        "risk_tier": risk_tier,
        "bmi_category": bmi_cat,
    }


# ── Core prediction logic (shared by /predict and /report) ────────────────
def _run_ensemble_prediction(data: UserInput) -> dict:
    """Run the full 3-model ensemble: feature engineering, prediction,
    SHAP explainability, and personalised plan generation.
    Returns a dict consumed by both /predict and /report endpoints."""

    bmi = round(data.weight / (data.height ** 2), 2)

    # ── Model 1: clinical prediction ──────────────────────────────────────
    input_df      = engineer_features(data, bmi)
    input_scaled  = scaler.transform(input_df) if scaler is not None else input_df.values
    prob_m1       = float(model.predict_proba(input_scaled)[0][1])

    # ── Model 2: BRFSS Lifestyle ──────────────────────────────────────────
    prob_m2 = prob_m1
    input_df_brfss = None
    if model_brfss is not None:
        try:
            input_df_brfss = engineer_features_brfss(data)
            prob_m2 = float(model_brfss.predict_proba(input_df_brfss)[0][1])
        except Exception as brfss_err:
            print(f"[WARN] Model 2 (BRFSS) failed, using M1 fallback: {brfss_err}")
            prob_m2 = prob_m1

    # ── Model 3: Pima Biometric ───────────────────────────────────────────
    prob_m3 = prob_m1
    input_df_pima = None
    if model_pima is not None:
        try:
            input_df_pima = engineer_features_pima(data)
            prob_m3 = float(model_pima.predict_proba(input_df_pima)[0][1])
        except Exception as pima_err:
            print(f"[WARN] Model 3 (Pima) failed, using M1 fallback: {pima_err}")
            prob_m3 = prob_m1

    # ── 3-Model Ensemble (Confidence-Weighted / Stacked / Fixed-Weight) ─────
    has_clinical = (data.HbA1c_level is not None and data.blood_glucose_level is not None)
    use_stacking = meta_model is not None

    if USE_CONFIDENCE_WEIGHTING:
        # ── Alternative: Confidence-weighted ensemble ────────────────────
        m1_cov, m2_cov, m3_cov = _compute_field_coverage(data)
        prob_combined, (W1, W2, W3) = confidence_weighted_ensemble(
            prob_m1, prob_m2, prob_m3, m1_cov, m2_cov, m3_cov)
        W1, W2, W3 = round(W1, 2), round(W2, 2), round(W3, 2)
    elif use_stacking:
        # Stacked meta-model: learned combination from out-of-fold predictions.
        # Input: [prob_m1, prob_m2, prob_m3]  — 3 features only.
        # has_clinical is NOT a meta-model feature (it would leak the label during training).
        # Instead we post-scale the stacked prob to reflect clinical-data presence.
        meta_input = np.array([[prob_m1, prob_m2, prob_m3]])
        prob_stacked = float(meta_model.predict_proba(meta_input)[0][1])

        # Blend stacked output with fixed-weight output based on has_clinical.
        # When labs are provided, trust the stacked result more; otherwise rely
        # on fixed weights tuned for the no-lab scenario.
        if has_clinical:
            W1, W2, W3 = W1_WITH_CLINICAL, W2_WITH_CLINICAL, W3_WITH_CLINICAL
            prob_fixed = W1 * prob_m1 + W2 * prob_m2 + W3 * prob_m3
            prob_combined = 0.6 * prob_stacked + 0.4 * prob_fixed
        else:
            prob_combined = prob_stacked

        # Extract learned weights for display (all 3 coefs = model probabilities)
        coefs     = meta_model.coef_[0]   # shape (3,)
        abs_coefs = np.abs(coefs)
        W1 = round(abs_coefs[0] / abs_coefs.sum(), 2)
        W2 = round(abs_coefs[1] / abs_coefs.sum(), 2)
        W3 = round(abs_coefs[2] / abs_coefs.sum(), 2)
    else:
        # Fallback: fixed-weight soft voting
        W1 = W1_WITH_CLINICAL    if has_clinical else W1_WITHOUT_CLINICAL
        W2 = W2_WITH_CLINICAL    if has_clinical else W2_WITHOUT_CLINICAL
        W3 = W3_WITH_CLINICAL    if has_clinical else W3_WITHOUT_CLINICAL
        prob_combined = W1 * prob_m1 + W2 * prob_m2 + W3 * prob_m3

    percentage    = round(prob_combined * 100, 2)
    prediction    = int(prob_combined >= 0.50)

    # ── SHAP for ALL 3 models ─────────────────────────────────────────────
    shap_data = []

    # --- Model 1: Clinical SHAP ---
    if shap_explainer is not None:
        try:
            shap_values = shap_explainer.shap_values(input_scaled)
            # shap_values can be:
            #   list of arrays  — TreeExplainer on multi-class (LightGBM binary = 2-element list)
            #   3-D ndarray     — newer shap versions for binary classifiers
            #   2-D ndarray     — single-output case
            if isinstance(shap_values, list):
                # Binary classifier: index [1] is the positive class (diabetes)
                sv = shap_values[1][0]
            elif hasattr(shap_values, 'ndim') and shap_values.ndim == 3:
                # (n_samples, n_features, n_classes) — take class-1, sample-0
                sv = shap_values[0, :, 1]
            else:
                sv = shap_values[0]
            value_labels_m1 = {
                "hypertension": "Yes" if data.hypertension else "No",
                "gender_male":  data.gender,
                "smoking_risk": data.smoking_history,
            }
            shap_data.extend(_build_shap_list(FEATURES, sv, DISPLAY_NAMES_M1, value_labels_m1, "Clinical", exclude=SHAP_EXCLUDE_M1))
        except Exception as e:
            print(f"[WARN] SHAP (Model 1) failed: {e}")
            traceback.print_exc()

    # --- Model 2: BRFSS Lifestyle SHAP ---
    if shap_explainer_brfss is not None and model_brfss is not None and input_df_brfss is not None:
        try:
            preprocessor_brfss = model_brfss.named_steps['preprocessor']
            input_brfss_transformed = preprocessor_brfss.transform(input_df_brfss)
            shap_vals_brfss = shap_explainer_brfss.shap_values(input_brfss_transformed)
            # shap_vals_brfss can be:
            #   list of arrays  — TreeExplainer binary: [class0(n,f), class1(n,f)] — use class 1, sample 0
            #   3-D ndarray     — (n_samples, n_features, n_classes) — take class-1, sample-0
            #   2-D ndarray     — single-output (n_samples, n_features) — take sample-0
            if isinstance(shap_vals_brfss, list):
                sv_brfss = shap_vals_brfss[1][0]
            elif hasattr(shap_vals_brfss, 'ndim') and shap_vals_brfss.ndim == 3:
                sv_brfss = shap_vals_brfss[0, :, 1]
            else:
                sv_brfss = shap_vals_brfss[0]
            value_labels_brfss = {
                "HighBP": "Yes" if data.HighBP else "No",
                "HighChol": "Yes" if data.HighChol else "No",
                "CholCheck": "Yes" if data.CholCheck else "No",
                "Stroke": "Yes" if data.Stroke else "No",
                "HeartDiseaseorAttack": "Yes" if data.HeartDiseaseorAttack else "No",
                "PhysActivity": "Yes" if data.PhysActivity else "No",
                "Fruits": "Yes" if data.Fruits else "No",
                "Veggies": "Yes" if data.Veggies else "No",
                "HvyAlcoholConsump": "Yes" if data.HvyAlcoholConsump else "No",
                "DiffWalk": "Yes" if data.DiffWalk else "No",
                "poor_health_days": "0",
                "low_income_no_doc": "No",
            }
            ct = preprocessor_brfss
            transformed_feature_names = []
            for name, trans, cols in ct.transformers_:
                transformed_feature_names.extend(cols if isinstance(cols, list) else list(cols))
            shap_data.extend(_build_shap_list(transformed_feature_names, sv_brfss, DISPLAY_NAMES_BRFSS, value_labels_brfss, "Lifestyle", exclude=SHAP_EXCLUDE_BRFSS))
        except Exception as e:
            print(f"[WARN] SHAP (Model 2 - BRFSS) failed: {e}")
            traceback.print_exc()

    # --- Model 3: Pima Biometric SHAP ---
    if shap_explainer_pima is not None and model_pima is not None and input_df_pima is not None:
        try:
            preprocessor_pima = model_pima.named_steps['preprocessor']
            input_pima_transformed = preprocessor_pima.transform(input_df_pima)
            # KernelExplainer returns a list [shap_class0, shap_class1]; use class-1 (diabetes)
            shap_vals_pima = shap_explainer_pima.shap_values(input_pima_transformed, silent=True)
            if isinstance(shap_vals_pima, list):
                # Binary output: index [1] = positive class (diabetes)
                sv_pima = shap_vals_pima[1][0]
            elif hasattr(shap_vals_pima, 'ndim') and shap_vals_pima.ndim == 3:
                sv_pima = shap_vals_pima[0, :, 1]
            else:
                sv_pima = shap_vals_pima[0]
            pedigree_val = compute_pedigree(data)
            value_labels_pima = {
                "Glucose": str(float(data.blood_glucose_level)) if data.blood_glucose_level else "117.0",
                "BloodPressure": str(float(data.blood_pressure)) if data.blood_pressure else "72.0",
                "BMI": f"{bmi}",
                "DiabetesPedigreeFunction": f"{pedigree_val}",
                "Age": str(int(data.age)),
                "glucose_category": str(int(input_df_pima['glucose_category'].iloc[0])),
                "bmi_category": str(int(input_df_pima['bmi_category'].iloc[0])),
                "age_group": str(int(input_df_pima['age_group'].iloc[0])),
            }
            ct_pima = preprocessor_pima
            transformed_feature_names_pima = []
            for name, trans, cols in ct_pima.transformers_:
                transformed_feature_names_pima.extend(cols if isinstance(cols, list) else list(cols))
            shap_data.extend(_build_shap_list(transformed_feature_names_pima, sv_pima, DISPLAY_NAMES_PIMA, value_labels_pima, "Pima", exclude=SHAP_EXCLUDE_PIMA))
        except Exception as e:
            print(f"[WARN] SHAP (Model 3 - Pima) failed: {e}")
            traceback.print_exc()

    # Sort all SHAP features by absolute impact (descending)
    shap_data.sort(key=lambda x: x['abs_shap'], reverse=True)
    if shap_data:
        global_max = max(item['abs_shap'] for item in shap_data)
        if global_max > 0:
            for item in shap_data:
                item['bar_pct'] = round(item['abs_shap'] / global_max * 100, 1)

    # ── LIME Explanation (instance-level, complements SHAP) ─────────────────
    lime_data = []
    if lime_explainer is not None and model is not None and scaler is not None:
        try:
            # LIME predict function: wraps the full Model 1 (clinical) pipeline.
            # Pass a named DataFrame so sklearn doesn't warn about missing feature names.
            def _lime_predict_fn(X_raw):
                X_df = pd.DataFrame(X_raw, columns=FEATURES)
                X_scaled = scaler.transform(X_df)
                return model.predict_proba(X_scaled)

            lime_exp = lime_explainer.explain_instance(
                input_df.values[0],
                _lime_predict_fn,
                num_features=6,
                top_labels=2,   # always compute both labels so label=1 is available
            )
            # Prefer positive-class explanation (diabetes = 1).
            # LIME only stores labels it computed; fall back to label 0 and
            # negate weights so positive weight still means "raises diabetes risk".
            if 1 in lime_exp.local_exp:
                lime_label  = 1
                weight_sign = 1.0
            else:
                lime_label  = 0
                weight_sign = -1.0

            lime_list = lime_exp.as_list(label=lime_label)
            max_lime = max(abs(v) for _, v in lime_list) if lime_list else 1.0

            LIME_DISPLAY = {
                "age": "Age", "bmi": "BMI", "hypertension": "Hypertension",
                "heart_disease": "Heart Disease", "gender_male": "Gender",
                "smoking_risk": "Smoking History", "smoking_unknown": "Smoking Unknown",
                "age_group": "Age Group", "bmi_category": "BMI Category",
            }

            for feat_rule, weight in lime_list:
                # Parse the feature name from LIME's rule string (e.g., "age > 45.00")
                feat_name = feat_rule.split()[0] if feat_rule else feat_rule
                display_name = LIME_DISPLAY.get(feat_name, feat_rule)
                adj_weight = weight * weight_sign
                lime_data.append({
                    "feature": display_name,
                    "rule": feat_rule,
                    "weight": round(float(adj_weight), 4),
                    "abs_weight": round(abs(float(adj_weight)), 4),
                    "direction": "positive" if adj_weight > 0 else "negative",
                    "bar_pct": round(abs(float(adj_weight)) / max_lime * 100, 1) if max_lime > 0 else 0,
                })
        except Exception as e:
            print(f"[WARN] LIME explanation failed: {e}")
            traceback.print_exc()

    # ── Personalised plan ─────────────────────────────────────────────────
    plan = generate_plan(data, bmi, percentage)

    return {
        "bmi": bmi, "prob_m1": prob_m1, "prob_m2": prob_m2, "prob_m3": prob_m3,
        "percentage": percentage, "prediction": prediction,
        "has_clinical": has_clinical, "W1": W1, "W2": W2, "W3": W3,
        "shap_data": shap_data, "lime_data": lime_data, "plan": plan,
        "use_stacking": use_stacking,
    }


# ── Endpoints ─────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    html_path = BASE_DIR / "static" / "index.html"
    with html_path.open("r", encoding="utf-8") as f:
        return f.read()


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Return 204 No Content so browsers stop logging a 404 on every visit."""
    return Response(status_code=204)


@app.get("/health")
def health_check():
    return JSONResponse(content={
        "status":            "ok" if model is not None else "error",
        "model1_clinical":   "loaded" if model is not None else "missing",
        "model2_brfss":      "loaded" if model_brfss is not None else "missing — run model_brfss.py",
        "model3_pima":       "loaded" if model_pima is not None else "missing — run model_pima.py",
        "meta_model":        "loaded (stacking)" if meta_model is not None else "not loaded (using fixed weights)",
        "lime_explainer":    "loaded" if lime_explainer is not None else "not loaded",
        "ensemble_active":   model is not None and model_brfss is not None and model_pima is not None,
    }, status_code=200 if model is not None else 500)


@app.get("/version")
def version():
    return JSONResponse(content={"version": "1.0.0"}, status_code=200)


@app.post("/predict")
def predict_result(data: UserInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded. Check server logs.")

    try:
        res = _run_ensemble_prediction(data)

        return JSONResponse(
            status_code=200,
            content={
                "diabetes_probability": f"{res['percentage']}%",
                "probability":          res['percentage'],
                "prediction":           res['prediction'],
                "message":              "Diabetes" if res['prediction'] == 1 else "No Diabetes",
                "shap_features":        res['shap_data'],
                "lime_features":        res.get('lime_data', []),
                "plan":                 res['plan'],
                # Per-model breakdown for transparency
                "prob_clinical":  round(res['prob_m1'] * 100, 2),
                "prob_lifestyle": round(res['prob_m2'] * 100, 2),
                "prob_pima":      round(res['prob_m3'] * 100, 2),
                "ensemble_weights": {
                    "model1_clinical":  res['W1'],
                    "model2_lifestyle": res['W2'],
                    "model3_pima":      res['W3'],
                    "clinical_data_provided": res['has_clinical'],
                    "use_stacking": res.get('use_stacking', False),
                },
            },
        )
    except Exception as e:
        logger.error("Prediction failed", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal prediction error occurred. Please try again or check server logs."
        )


@app.post("/report")
def generate_report(data: UserInput):
    """Generate and return a full medical PDF report."""
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    try:
        res = _run_ensemble_prediction(data)

        # Patient data dict for PDF
        patient_data = {
            "name":                "Anonymous Patient",
            "age":                 int(data.age),
            "gender":              data.gender,
            "smoking_history":     data.smoking_history,
            "bmi":                 res['bmi'],
            "blood_glucose_level": data.blood_glucose_level,
            "HbA1c_level":         data.HbA1c_level,
            "hypertension":        data.hypertension,
            "heart_disease":       data.heart_disease,
            "blood_pressure":      data.blood_pressure,
            "parent_with_diabetes": getattr(data, 'parent_with_diabetes', 0),
            "sibling_with_diabetes": getattr(data, 'sibling_with_diabetes', 0),
            "grandparent_with_diabetes": getattr(data, 'grandparent_with_diabetes', 0),
            "two_or_more_relatives": getattr(data, 'two_or_more_relatives', 0),
            "height":              data.height,
            "weight":              data.weight,
            # Lifestyle flags
            "HighBP":              data.HighBP,
            "HighChol":            data.HighChol,
            "PhysActivity":        data.PhysActivity,
            "Stroke":              data.Stroke,
            "DiffWalk":            data.DiffWalk,
            "Fruits":              data.Fruits,
            "Veggies":             data.Veggies,
            "high_sugar_diet":     data.high_sugar_diet,
            "high_stress":         data.high_stress,
        }

        prediction_result = {
            "probability": res['percentage'],
            "prediction":  res['prediction'],
            "message":     "Diabetes" if res['prediction'] == 1 else "No Diabetes",
            # Per-model breakdown for the PDF
            "prob_clinical":  round(res['prob_m1'] * 100, 2),
            "prob_lifestyle": round(res['prob_m2'] * 100, 2),
            "prob_pima":      round(res['prob_m3'] * 100, 2),
            "weight_clinical":  res['W1'],
            "weight_lifestyle": res['W2'],
            "weight_pima":      res['W3'],
            "has_clinical":     res['has_clinical'],
        }

        pdf_bytes = generate_pdf_report(patient_data, prediction_result, res['shap_data'], res['plan'], lime_features=res.get('lime_data', []))
        filename = f"diabetes_report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )

    except Exception as e:
        logger.error("Report generation failed", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while generating the PDF report. Please try again."
        )


@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """
    RAG-based health chatbot powered by LangGraph + Gemini 1.5 Flash.
    Requires GOOGLE_API_KEY env variable (free at aistudio.google.com).
    """
    return await handle_chat(request)


# ── In-memory session profile store ──────────────────────────────────────────
# Keyed by session_id; holds latest form_data + prediction_result so the
# chatbot can reference the user's actual health numbers.
_session_profiles: dict = {}


@app.post("/update_profile")
async def update_profile(payload: dict):
    """
    Store the user's form data + prediction result against their session_id.
    Called automatically by the frontend after every successful prediction.
    The chatbot can query this store to personalise its answers.
    """
    session_id = payload.get("session_id")
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id is required")
    _session_profiles[session_id] = {
        "form_data":        payload.get("form_data", {}),
        "prediction_result": payload.get("prediction_result", {}),
    }
    return JSONResponse(content={"status": "ok", "session_id": session_id})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)