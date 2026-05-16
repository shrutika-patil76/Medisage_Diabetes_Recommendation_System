# MediSage AI — Diabetes Medication Recommendation System

A full-stack clinical decision support system that combines ML-based medication prediction, ADA 2024 guideline rules, and diabetes diagnosis — trained on two real-world datasets.

## System Overview

```
Patient Input (Age, HbA1c, Glucose, BMI)
        │
        ▼
┌─────────────────────┐
│  Diabetes Diagnosis  │  ← PIMA Indians model (RF, AUC 0.814)
│  Diabetic / Not?     │
└─────────────────────┘
        │ (if diabetic)
        ▼
┌──────────────────────────────────────────────┐
│           Medication Recommendation           │
│                                              │
│  ML Model (XGBoost)    ADA 2024 Guidelines   │
│  130-US 101,766 recs   Evidence-based rules  │
│  AUC up to 0.894       Metformin, Insulin... │
│                                              │
│         Concordance Analysis                 │
│    Where do ML and rules agree/disagree?     │
└──────────────────────────────────────────────┘
        │
        ▼
   SHAP Explainability — which features drove the prediction
```

## Datasets

| Dataset | Records | Purpose |
|---|---|---|
| Diabetes 130-US Hospitals (1999–2008) | 101,766 | Primary medication recommendation |
| NHANES 2013–2018 (10 cycles) | 7,811 diabetic | Secondary validation |
| PIMA Indians Diabetes | 768 | Diabetes diagnosis check |

## Models Trained

| Dataset | Models | Medications | Best AUC |
|---|---|---|---|
| 130-US Baseline | RF + SVM + XGBoost | 8 | 0.894 |
| 130-US Improved (SMOTE) | RF + SVM + XGBoost | 8 | 0.894 |
| NHANES | RF + SVM + XGBoost | 4 | 0.736 |
| Diagnosis (PIMA) | Random Forest | Binary | 0.814 |

## Quick Start

### 1. Install dependencies
```bash
pip install -r api/requirements.txt
npm install
```

### 2. Train models (if not already trained)
```bash
python ml_training/diabetes_130us/2_preprocess.py
python ml_training/diabetes_130us/3_train_models.py
python ml_training/diabetes_130us/5_train_improved.py
python ml_training/diabetes_diagnosis/1_train_diagnosis_model.py
```

### 3. Start API
```bash
python api/app.py
```

### 4. Start frontend
```bash
npm run dev
```

Open http://localhost:5173 (or 8081 if port is busy)

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /api/health | Health check |
| POST | /api/diagnose | Diabetes diagnosis (PIMA model) |
| POST | /api/predict | ML medication recommendation |
| POST | /api/rule_based | ADA 2024 guideline recommendations |
| POST | /api/compare | RF vs SVM vs XGBoost comparison |
| GET | /api/info | Model information |

All POST endpoints require `X-API-Key: demo-key-change-in-production` header.

## Project Structure

```
medisage-ai/
├── api/
│   ├── app.py              Flask API (6 endpoints)
│   └── requirements.txt
│
├── ml_training/
│   ├── diabetes_130us/     130-US Hospital pipeline
│   │   ├── 1_download_dataset.py
│   │   ├── 2_preprocess.py
│   │   ├── 3_train_models.py
│   │   ├── 4_research_plots.py    (22 IEEE figures)
│   │   ├── 5_train_improved.py    (SMOTE)
│   │   ├── 6_compare_results.py
│   │   └── 7_preprocessing_paper.py
│   ├── nhanes/             NHANES pipeline
│   │   ├── 1_download_nhanes.py
│   │   ├── 2_preprocess_nhanes.py
│   │   ├── 3_train_nhanes.py
│   │   └── 4_nhanes_plots.py      (12 IEEE figures)
│   └── diabetes_diagnosis/
│       └── 1_train_diagnosis_model.py
│
├── src/                    React + TypeScript frontend
│   ├── pages/
│   │   ├── Index.tsx       Home / landing page
│   │   ├── Assessment.tsx  Patient input form
│   │   ├── Results.tsx     ML + Rules + Diagnosis results
│   │   └── Performance.tsx Model performance analytics
│   ├── components/         UI components
│   └── lib/api.ts          API client
│
├── data/
│   ├── diabetes_130us/     Raw + preprocessed 130-US data
│   ├── nhanes/             Raw + preprocessed NHANES data
│   └── pima_diabetes.csv   PIMA diagnosis dataset
│
└── results/
    ├── diabetes_130us/     Models, artifacts, plots, reports
    ├── nhanes/             Models, artifacts, plots, reports
    └── diagnosis_model/    PIMA diagnosis model
```

## Research Figures

- **34 IEEE-format figures** (300 DPI, Times New Roman, tight layout)
- 22 figures for 130-US dataset → `results/diabetes_130us/plots/`
- 12 figures for NHANES dataset → `results/nhanes/plots/`

Covers: missing data analysis, correlation heatmaps, before/after preprocessing, model comparison bars, AUC/F1 heatmaps, radar charts, confusion matrices, ROC curves, PR curves, feature importance, CV boxplots, threshold sensitivity, SMOTE comparison.
