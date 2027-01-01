# Pass-or-Fail Predictor (Task 7 AI Mini-App)

A lightweight Streamlit web app (plus an optional Gradio version) that estimates the chance a student passes an exam (final score **40 or more**) from five study habits. Built as a practice project for the **Workora AI & Machine Learning Internship** using synthetic (made-up) student data.

This app demonstrates how a trained scikit-learn model can be saved once, loaded cleanly inside a web interface, and documented honestly with its metrics and limitations.

## About the Model

- **Model:** Logistic regression (`SimpleImputer` + `StandardScaler` + `LogisticRegression`) saved in `model.joblib` with `scikit-learn 1.9.0`.
- **Data:** `ml_student_scores_v1.csv` — 400 made-up students (320 training / 80 testing, stratified 80/20 split).
- **Inputs:** Study hours per week, attendance (%), sleep hours per night, practice tests taken, and previous score (0–100).
- **Output:** Estimated probability of passing, plus a plain-language label (`Likely to pass` or `At risk of failing`).
- **Test metrics (80 unseen students):**
  - Accuracy: **0.900** (72/80 correct)
  - Precision (fail): **0.857** (12/14 flagged actually failed)
  - Recall (fail): **0.667** (12/18 failing students caught)

Full details, weaknesses, fairness concerns, and safe-use guidance: see [MODEL_REPORT.md](../MODEL_REPORT.md).

## How to Run Locally

Requires **Python 3.10 or newer**.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# Windows cmd.exe:     .venv\Scripts\activate.bat
# macOS or Linux:      source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain the model and regenerate model.joblib & model_info.json
python train_model.py

# 4. Run the Streamlit app
streamlit run app.py
```

The app opens automatically in your browser (typically at `http://localhost:8501`).

> **Note:** If you see a `scikit-learn` version mismatch warning when loading `model.joblib`, run `python train_model.py` once to re-save the model for your installed version.

**Optional Gradio version:**

```bash
pip install gradio
python app_gradio.py
```

## Files

| File | Description |
| --- | --- |
| `app.py` | Streamlit web app with study-habit inputs, prediction, and model note |
| `app_gradio.py` | Optional Gradio version of the same predictor |
| `train_model.py` | Trains, evaluates, and saves `model.joblib` and `model_info.json` |
| `model.joblib` | Pre-trained logistic regression pipeline (`scikit-learn 1.9.0`) |
| `model_info.json` | Saved feature ranges, medians, metrics, and metadata displayed by the app |
| `requirements.txt` | Python dependencies (`streamlit`, `scikit-learn`, `pandas`, `joblib`) |
| `ml_student_scores_v1.csv` | Synthetic dataset of 400 made-up students |
| `MODEL_REPORT.md` | Concise one-page model report (data, metrics, weaknesses, fairness) |

## Limits

This app is for **learning and practice only**. It was trained on synthetic data, misses roughly one-third of failing students (66.7% recall on fail), and knows nothing about health, family circumstances, or exam-day context. Never use it to make real decisions about students.
