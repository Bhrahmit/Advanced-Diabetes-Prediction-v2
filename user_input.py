from pydantic import BaseModel, Field, field_validator
from typing import Literal, Annotated, Optional


class UserInput(BaseModel):
    # ── Core demographic / biometric ─────────────────────────────────────────
    gender: Annotated[
        Literal["Male", "Female", "Other"],
        Field(..., title="Gender", examples=["Male", "Female", "Other"]),
    ]
    age: Annotated[int, Field(..., title="Age", gt=0, lt=150)]

    # ── Realistic physiological bounds to prevent garbage-in / garbage-out ───
    height: Annotated[
        float,
        Field(..., title="Height (m)", gt=0.5, lt=2.5,
              description="Height in metres. Valid range: 0.5 – 2.5 m"),
    ]
    weight: Annotated[
        float,
        Field(..., title="Weight (kg)", gt=10.0, lt=350.0,
              description="Weight in kilograms. Valid range: 10 – 350 kg"),
    ]

    # ── Clinical history ─────────────────────────────────────────────────────
    hypertension: Optional[
        Annotated[Literal[0, 1], Field(title="Hypertension", description="0 = No, 1 = Yes")]
    ] = 0
    heart_disease: Optional[
        Annotated[Literal[0, 1], Field(title="Heart Disease", description="0 = No, 1 = Yes")]
    ] = 0

    # Canonical smoking values — normalised to lowercase "no info" consistently
    smoking_history: Annotated[
        Literal["never", "current", "former", "no info"],
        Field(title="Smoking History", examples=["never", "current", "former", "no info"]),
    ] = "no info"

    @field_validator("smoking_history", mode="before")
    @classmethod
    def normalise_smoking(cls, v: str) -> str:
        """Accept legacy capitalisation variants and normalise to lowercase 'no info'."""
        if isinstance(v, str):
            normalised = v.strip()
            if normalised.lower() in ("no info", "no information", "unknown"):
                return "no info"
            return normalised.lower()
        return v

    # ── Clinical lab values (optional — Model 1 weights higher when provided) ─
    HbA1c_level: Optional[
        Annotated[float, Field(title="HbA1c Level (%)", gt=0)]
    ] = None
    blood_glucose_level: Optional[
        Annotated[float, Field(title="Blood Glucose (mg/dL)", gt=0)]
    ] = None

    # ── MODEL 2 — BRFSS Lifestyle fields ─────────────────────────────────────
    HighBP: Optional[Literal[0, 1]] = 0
    HighChol: Optional[Literal[0, 1]] = 0
    CholCheck: Optional[Literal[0, 1]] = 1          # default: checked
    PhysActivity: Optional[Literal[0, 1]] = 1       # default: active
    Fruits: Optional[Literal[0, 1]] = 0
    Veggies: Optional[Literal[0, 1]] = 0
    HvyAlcoholConsump: Optional[Literal[0, 1]] = 0
    Stroke: Optional[Literal[0, 1]] = 0
    DiffWalk: Optional[Literal[0, 1]] = 0
    HeartDiseaseorAttack: Optional[Literal[0, 1]] = 0   # BRFSS-specific (≠ heart_disease above)

    # BRFSS poor-health fields — collected to avoid the inference/training mismatch
    # where training data used real MentHlth+PhysHlth but inference always used 0.
    mental_health_days: Optional[
        Annotated[int, Field(title="Days of poor mental health (last 30 days)", ge=0, le=30)]
    ] = 0
    physical_health_days: Optional[
        Annotated[int, Field(title="Days of poor physical health (last 30 days)", ge=0, le=30)]
    ] = 0

    # Low-income / no-doctor-cost access flag (BRFSS survey derived)
    low_income_no_doc: Optional[Literal[0, 1]] = 0

    # ── MODEL 3 — Pima-specific fields ───────────────────────────────────────
    # Pregnancies, SkinThickness are NOT collected from the user.
    # They are imputed in engineer_features_pima() using dataset medians.

    blood_pressure: Optional[
        Annotated[float, Field(title="Blood Pressure (Diastolic mmHg)", gt=0)]
    ] = None

    insulin: Optional[
        Annotated[float, Field(title="Insulin (mu U/ml)", ge=0)]
    ] = None

    parent_with_diabetes: Optional[Literal[0, 1]] = 0
    sibling_with_diabetes: Optional[Literal[0, 1]] = 0
    grandparent_with_diabetes: Optional[Literal[0, 1]] = 0
    two_or_more_relatives: Optional[Literal[0, 1]] = 0

    # ── Oral Glucose Tolerance Test value (used by Pima model as 'Glucose') ──
    # blood_glucose_level (above) maps to Pima's 'Glucose' field when provided.
    # If not provided, the Pima feature-engineer uses a safe default (117 mg/dL,
    # the dataset median after zero-imputation).

    # ── Extra context fields — not fed to any model, used for plan personalisation
    parental_diabetes: Optional[Literal[0, 1]] = 0   # family history flag
    high_sugar_diet: Optional[Literal[0, 1]] = 0     # self-reported high sugar intake
    high_stress: Optional[Literal[0, 1]] = 0         # self-reported stress