# Advanced Diabetes Prediction

An AI-powered diabetes risk prediction project built with FastAPI, machine learning models, SHAP explanations, PDF reporting, and a RAG-based health chatbot.

## What It Does

- Predicts diabetes risk from clinical, lifestyle, and biometric inputs.
- Serves a web UI from the FastAPI backend.
- Returns model explanations with SHAP.
- Generates a downloadable PDF medical report.
- Includes a chatbot endpoint powered by LangGraph + Gemini.

## Project Structure

- `app.py` - FastAPI app, prediction API, report generation, chatbot endpoint.
- `index.html` - Main frontend served at `/`.
- `static/index.html` - Additional static frontend file.
- `model.py` - Clinical model training / feature engineering pipeline.
- `model_brfss.py` - BRFSS lifestyle model training.
- `model_pima.py` - Pima Indians model training.
- `chatbot.py` - RAG chatbot logic.
- `pdf_report.py` - PDF report generation.
- `user_input.py` - Request schema.
- `Dataset/` - Training datasets.
- `*.pkl` - Saved trained models and preprocessing artifacts.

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