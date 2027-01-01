# Model Report: Pass-or-Fail Predictor

**Workora AI & Machine Learning Internship — Task 7 of 7**  
**Intern ID:** `WKR-DEC26TOJAN27-5060`  
**Repository:** [workora-ai-ml-internship/task-7-ai-mini-app](https://github.com/dhiraj-vaidya-21/workora-ai-ml-internship/tree/main/task-7-ai-mini-app)

---

## 1. Purpose

This is a **practice-only student pass/fail prediction app** built as a learning project for the Workora AI & ML Internship. It estimates the chance that a made-up student passes an exam (defined as a final score of **40 or more**) based on five study-habit inputs, and demonstrates how to wrap a trained model into a simple web app with clear limitations.

> **Do not use this app for real academic decisions.** It must never be used for grading, admissions, probation, or any real evaluation of students.

## 2. Data Used

| Item | Details |
| --- | --- |
| **File & source** | `ml_student_scores_v1.csv` — synthetic (made-up) practice dataset from the Workora Task Kit |
| **Rows** | 400 made-up students (310 pass / 77.5%, 90 fail / 22.5%) |
| **Input features (5)** | `study_hours_per_week`, `attendance_pct`, `sleep_hours`, `practice_tests_taken`, `previous_score` |
| **Target** | Binary pass/fail label (`1` = pass if `final_score >= 40`, `0` = fail otherwise) |
| **Missing values** | `study_hours_per_week` (15), `attendance_pct` (4), `sleep_hours` (14) — filled using `SimpleImputer(strategy='median')` fit on training data only |
| **Train / test split** | 320 train / 80 test (stratified 80/20 split, `random_state=42`) |

## 3. Model & Metrics

- **Model:** Logistic Regression (`model.joblib`, saved with `scikit-learn 1.9.0`)
- **Pipeline:** `SimpleImputer(strategy='median')` → `StandardScaler()` → `LogisticRegression(max_iter=1000)`

| Metric (80 unseen test students) | Value | Plain-language meaning |
| --- | --- | --- |
| **Accuracy** | **0.900** | Got 72 out of 80 test predictions right (90.0%) |
| **Precision (fail)** | **0.857** | Of 14 students flagged as failing, 12 actually failed (2 false alarms) |
| **Recall (fail)** | **0.667** | Of 18 students who actually failed, caught 12 (6 missed) |
| **Baseline (always predict pass)** | **0.775** | Predicting "pass" for every student gets 62 out of 80 right |

**Test-set confusion matrix (80 students):**

| | Predicted Fail | Predicted Pass | Total |
| --- | :---: | :---: | :---: |
| **Actual Fail** | 12 | 6 | 18 |
| **Actual Pass** | 2 | 60 | 62 |

## 4. Known Weaknesses

1. **Misses roughly one-third of failing students:** Recall for the fail class is **0.667** (66.7%), meaning **6 out of 18** failing test students were predicted as likely to pass.
2. **Small synthetic test set:** The evaluation uses only **80 test rows** (including just 18 failing students), so a few different examples can change precision and recall substantially.
3. **Version and range limits:** The saved `model.joblib` was built with `scikit-learn 1.9.0`. Loading it with another version triggers a compatibility warning — re-run `python train_model.py` if your environment differs. Inputs outside the training data ranges (e.g., unusual hours or scores) are also unreliable.

## 5. Fairness & Limits

- **Synthetic data only:** All 400 records are made up and do not represent real students, schools, or demographic groups.
- **Missing real-world context:** The model knows **nothing** about health, family responsibilities, commute time, mental well-being, financial stress, or exam-day conditions. Lower attendance or fewer study hours often reflect life circumstances rather than lack of effort.
- **Cost of errors:** A missed failing student (false negative) might miss out on helpful support; a false alarm (false positive) could discourage or unfairly label a capable student.

## 6. Safe Use

- **Keep humans in charge:** In an educational prototype, a prediction should only **start a supportive conversation** with a teacher or mentor — never replace one.
- **Practice only:** Treat this app strictly as a demonstration of deploying and documenting a machine learning model responsibly.
