# A Three-Model Ensemble Architecture for Diabetes Risk Prediction

This project implements the research paper of the same name: a three-model diabetes risk prediction system that combines clinical, lifestyle, and biometric signals into a single FastAPI application. The platform is designed to be interpretable, report-ready, and interactive.

## Paper Summary

The paper proposes a weighted ensemble made from three separate models trained on three different datasets:

- a clinical model trained on the Diabetes Prediction Dataset,
- a lifestyle model trained on BRFSS 2015 health indicators,
- a biometric model trained on the Pima Indians Diabetes Dataset.

The ensemble adapts its weights depending on whether clinical lab values such as HbA1c and blood glucose are present. SHAP is used to explain predictions, ReportLab generates a PDF medical report, and a LangGraph-based chatbot provides conversational health guidance through Gemini.

## Main Contributions

- Combines three complementary diabetes datasets instead of relying on a single source.
- Uses XGBoost-based classifiers with SMOTE and stratified training.
- Applies dynamic ensemble weighting for clinical and non-clinical input scenarios.
- Exposes SHAP explanations for local feature-level interpretability.
- Generates a downloadable PDF report from each prediction.
- Includes a RAG chatbot for follow-up health questions.

## System Overview

- `app.py` serves the frontend and exposes the prediction, report, health, version, and chat endpoints.
- `model.py` contains the clinical training and feature-engineering pipeline.
- `model_brfss.py` trains the BRFSS lifestyle model.
- `model_pima.py` trains the Pima biometric model.
- `chatbot.py` implements the LangGraph + Gemini conversational assistant.
- `pdf_report.py` builds the report output.
- `user_input.py` defines the request schema.
- `Dataset/` stores the training datasets used in the paper.
- `*.pkl` files store the trained models and preprocessing artifacts.

## Key Methodology

- Clinical preprocessing removes invalid age and gender cases and clips unrealistic BMI values.
- Smoking history is encoded with both a risk score and an explicit unknown flag.
- Age and BMI are bucketed into clinically meaningful categories.
- BRFSS features are engineered from lifestyle indicators and risk proxies.
- Pima features are extended with derived interaction and category variables.
- Each model is evaluated in an imbalanced-learning pipeline using SMOTE.

## Results and Outputs

- Risk prediction as a probability and binary label.
- Per-model probability breakdown for transparency.
- SHAP-based explanation of the most important factors.
- A downloadable PDF report summarizing the prediction.
- A chatbot endpoint for contextual diabetes-related guidance.

## Requirements

- Python 3.10+ recommended
- Packages from `requirements.txt`
- `GOOGLE_API_KEY` for the chatbot endpoint

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add your Gemini API key in a `.env` file:

```env
GOOGLE_API_KEY=your_api_key_here
```

## Run the App

Start the FastAPI server with:

```bash
python app.py
```

Or run with Uvicorn directly:

```bash
uvicorn app:app --reload
```

Open the app in your browser at:

```text
http://127.0.0.1:8000
```

## API Endpoints

- `GET /` - Serves the web UI.
- `GET /health` - Model health check.
- `GET /version` - API version.
- `POST /predict` - Returns diabetes prediction and SHAP explanation.
- `POST /report` - Returns a PDF report.
- `POST /chat` - Chatbot endpoint.

## Notes

- The repository already includes the trained model artifacts required for inference.
- If you retrain the models, regenerate the `.pkl` files before running the API.
- The chatbot endpoint will return an error unless `GOOGLE_API_KEY` is set.