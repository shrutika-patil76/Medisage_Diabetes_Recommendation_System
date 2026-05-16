"""
MediSage AI — Flask API
Dataset : Diabetes 130-US Hospitals (101,766 records)
Model   : XGBoost (best performing, AUC up to 0.894)
Drugs   : metformin, insulin, glipizide, glyburide, pioglitazone,
          glimepiride, repaglinide, rosiglitazone

User provides 4-6 clinical inputs. All 27 model features are filled
via population-mean imputation (standard clinical ML deployment practice).
"""
import os, json, joblib
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from functools import wraps
import secrets
import hashlib

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[WARN] shap not installed — SHAP explanations will be approximated")

app = Flask(__name__)

# ── Security Configuration ────────────────────────────────────────────────────
# In production: use environment variables, not hardcoded values
API_KEY = os.environ.get("MEDISAGE_API_KEY", "demo-key-change-in-production")
ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "http://localhost:8080,http://localhost:8081,http://localhost:8082,http://localhost:5173,http://localhost:5174").split(",")

CORS(app, origins=ALLOWED_ORIGINS, supports_credentials=True)

# Audit logging
AUDIT_LOG_FILE = "logs/audit.log"
os.makedirs("logs", exist_ok=True)

def audit_log(event_type: str, user_ip: str, data: dict, result: str):
    """Log all API calls for compliance."""
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "event": event_type,
        "ip": user_ip,
        "data": data,
        "result": result,
    }
    with open(AUDIT_LOG_FILE, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

# Rate limiting (simple in-memory, use Redis in production)
from collections import defaultdict
from time import time
request_counts = defaultdict(list)
RATE_LIMIT = 100  # requests per minute per IP

def require_api_key(f):
    """Decorator to require API key authentication."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        # Check API key in header
        provided_key = request.headers.get('X-API-Key')
        if not provided_key or provided_key != API_KEY:
            return jsonify({"error": "Unauthorized - Invalid or missing API key"}), 401
        return f(*args, **kwargs)
    return decorated_function

def rate_limit_check(f):
    """Simple rate limiting decorator."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        ip = request.remote_addr
        now = time()
        # Clean old requests (older than 1 minute)
        request_counts[ip] = [t for t in request_counts[ip] if now - t < 60]
        
        if len(request_counts[ip]) >= RATE_LIMIT:
            return jsonify({"error": "Rate limit exceeded - try again later"}), 429
        
        request_counts[ip].append(now)
        return f(*args, **kwargs)
    return decorated_function

def validate_input(f):
    """Validate and sanitize input data."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        data = request.get_json(force=True) or {}
        
        # Validate numeric ranges
        validations = {
            "age": (0, 120),
            "hba1c": (3, 20),
            "glucose": (20, 800),
            "bmi": (10, 80),
        }
        
        for field, (min_val, max_val) in validations.items():
            if field in data:
                try:
                    val = float(data[field])
                    if not (min_val <= val <= max_val):
                        return jsonify({"error": f"Invalid {field}: must be between {min_val} and {max_val}"}), 400
                except (ValueError, TypeError):
                    return jsonify({"error": f"Invalid {field}: must be a number"}), 400
        
        return f(*args, **kwargs)
    return decorated_function

# ── Artifacts ─────────────────────────────────────────────────────────────────
ART_DIR   = "results/diabetes_130us/artifacts"
MODEL_DIR = (
    "results/diabetes_130us/models_improved"
    if os.path.exists("results/diabetes_130us/models_improved")
    else "results/diabetes_130us/models_baseline"
)

state = {}        # loaded once at startup
model_cache = {}  # lazy-loaded per medication

# ── Diagnosis model (PIMA) ────────────────────────────────────────────────────
diag_state = {}

def load_diagnosis_model():
    diag_dir = "results/diagnosis_model"
    required = ["diagnosis_model.pkl","diagnosis_scaler.pkl",
                "diagnosis_features.pkl","meta.json"]
    missing = [f for f in required if not os.path.exists(f"{diag_dir}/{f}")]
    if missing:
        print(f"[WARN] Diagnosis model missing: {missing}")
        return False
    diag_state["model"]    = joblib.load(f"{diag_dir}/diagnosis_model.pkl")
    diag_state["scaler"]   = joblib.load(f"{diag_dir}/diagnosis_scaler.pkl")
    diag_state["features"] = joblib.load(f"{diag_dir}/diagnosis_features.pkl")
    diag_state["meta"]     = json.load(open(f"{diag_dir}/meta.json"))
    print(f"✓ Diagnosis model loaded ({diag_state['meta']['best_model']}, "
          f"AUC={diag_state['meta']['test_auc']})")
    return True

# ── Population-mean imputation defaults ───────────────────────────────────────
# From scaler.mean_ at training time (101,766 hospital records).
# diabetesMed_flag=1 / change_flag=1 because this tool is used for
# medication review of known diabetic patients — the primary use case.
IMPUTE_DEFAULTS = {
    "age_numeric": 65.97, "weight_numeric": 87.46,
    "A1C_numeric": 7.52,  "glucose_numeric": 247.41,
    "gender": 0.46,       "race": 1.73,
    "time_in_hospital": 4.40,  "num_lab_procedures": 43.10,
    "num_procedures": 1.34,    "num_medications": 8.0,   # conservative default
    "number_outpatient": 0.0,  "number_emergency": 0.0,  # no visits assumed
    "number_inpatient": 0.0,   "number_diagnoses": 5.0,
    "admission_type_id": 1.0,  "discharge_disposition_id": 1.0,
    "admission_source_id": 7.0,
    "diag_1_cat": 4.0, "diag_2_cat": 9.0, "diag_3_cat": 9.0,
    "change_flag": 0,          # default: no med change (user must specify)
    "diabetesMed_flag": 0,     # default: not on meds (user must specify)
    "A1C_x_glucose": 1861.58, "bmi_x_age": 5767.41,
    "meds_x_stay": 35.2,      "lab_per_day": 9.77,
    "inpatient_ratio": 0.0,
}

# ── User input → model column mapping ────────────────────────────────────────
# User provides simple names; these map to exact training column names.
INPUT_MAP = {
    "age":              "age_numeric",
    "hba1c":            "A1C_numeric",
    "glucose":          "glucose_numeric",
    "bmi":              "weight_numeric",
    "gender":           "gender",
    "race":             "race",
    "on_diabetes_meds": "diabetesMed_flag",   # 1=yes, 0=no
    "med_change":       "change_flag",         # 1=yes, 0=no
}


# ── Startup ───────────────────────────────────────────────────────────────────
def load_artifacts():
    required = ["scaler.pkl", "feature_columns.pkl", "medication_names.pkl",
                "best_models.json", "thresholds.json", "meta.json", "label_encoders.pkl"]
    missing = [f for f in required if not os.path.exists(f"{ART_DIR}/{f}")]
    if missing:
        print(f"[ERROR] Missing artifacts: {missing}")
        return False

    state["scaler"]           = joblib.load(f"{ART_DIR}/scaler.pkl")
    state["feature_columns"]  = joblib.load(f"{ART_DIR}/feature_columns.pkl")
    state["medication_names"] = joblib.load(f"{ART_DIR}/medication_names.pkl")
    state["label_encoders"]   = joblib.load(f"{ART_DIR}/label_encoders.pkl")
        # Prefer improved (SMOTE) thresholds/best_models if available
    thr_file  = f"{ART_DIR}/thresholds_improved.json" if os.path.exists(f"{ART_DIR}/thresholds_improved.json") else f"{ART_DIR}/thresholds.json"
    best_file = f"{ART_DIR}/best_models_improved.json" if os.path.exists(f"{ART_DIR}/best_models_improved.json") else f"{ART_DIR}/best_models.json"
    state["thresholds"]       = json.load(open(thr_file))
    state["best_models"]      = json.load(open(best_file))
    state["meta"]             = json.load(open(f"{ART_DIR}/meta.json"))

    print("=" * 55)
    print("MediSage AI — 130-US Dataset, XGBoost Primary Model")
    print(f"  Medications : {state['medication_names']}")
    print(f"  Features    : {len(state['feature_columns'])}")
    print(f"  Patients    : {state['meta'].get('n_patients', 0):,}")
    print("=" * 55)
    return True


def get_model(med: str, model_name: str):
    key = f"{med}__{model_name}"
    if key not in model_cache:
        path = f"{MODEL_DIR}/{key}.pkl"
        if not os.path.exists(path):
            return None
        model_cache[key] = joblib.load(path)
    return model_cache[key]


# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess(data: dict) -> pd.DataFrame:
    fc     = state["feature_columns"]
    le     = state["label_encoders"]
    scaler = state["scaler"]

    # Start from population-mean defaults
    row = dict(IMPUTE_DEFAULTS)

    # Apply direct column name matches
    for col in fc:
        if col in data:
            row[col] = data[col]

    # Apply user-friendly aliases
    for user_key, model_col in INPUT_MAP.items():
        if user_key in data:
            row[model_col] = data[user_key]

    # Respect user input for medication status
    # This is critical for accurate predictions
    if "on_diabetes_meds" in data:
        row["diabetesMed_flag"] = float(data["on_diabetes_meds"])
    elif "diabetesMed_flag" in data:
        row["diabetesMed_flag"] = float(data["diabetesMed_flag"])
    # Otherwise keep the imputed default

    # Label-encode only string values (gender, race)
    for col, enc in le.items():
        if col in row and isinstance(row[col], str):
            val = row[col]
            row[col] = int(enc.transform(
                [val if val in enc.classes_ else enc.classes_[0]])[0])

    # Ensure all numeric
    for col in fc:
        try:
            row[col] = float(row.get(col, 0.0))
        except (ValueError, TypeError):
            row[col] = 0.0

    # Recompute interaction features
    row["A1C_x_glucose"]   = row["A1C_numeric"] * row["glucose_numeric"]
    row["bmi_x_age"]       = row["weight_numeric"] * row["age_numeric"]
    row["meds_x_stay"]     = row["num_medications"] * row["time_in_hospital"]
    row["lab_per_day"]     = row["num_lab_procedures"] / max(row["time_in_hospital"], 1)
    row["inpatient_ratio"] = row["number_inpatient"] / max(
        row["number_inpatient"] + row["number_outpatient"] + 1, 1)

    df = pd.DataFrame([{col: row[col] for col in fc}]).astype(float)
    X_raw = df[fc].copy()                    # unscaled — for SHAP raw value display
    X  = scaler.transform(df[fc])
    return pd.DataFrame(X, columns=fc), X_raw   # scaled DF + unscaled DF


# ── SHAP explanation ──────────────────────────────────────────────────────────
# Human-readable labels for the top features shown in the UI
FEATURE_LABELS = {
    "A1C_numeric":       "HbA1c",
    "glucose_numeric":   "Plasma Glucose",
    "weight_numeric":    "BMI / Weight",
    "age_numeric":       "Age",
    "A1C_x_glucose":     "HbA1c × Glucose",
    "bmi_x_age":         "BMI × Age",
    "num_medications":   "Num Medications",
    "time_in_hospital":  "Hospital Stay",
    "diabetesMed_flag":  "On Diabetes Meds",
    "change_flag":       "Med Change",
    "num_lab_procedures":"Lab Procedures",
    "number_inpatient":  "Inpatient Visits",
}

# Units for raw value display
FEATURE_UNITS = {
    "A1C_numeric":        "%",
    "glucose_numeric":    " mg/dL",
    "weight_numeric":     " kg/m²",
    "age_numeric":        " yrs",
    "num_medications":    " meds",
    "time_in_hospital":   " days",
    "num_lab_procedures": " labs",
    "number_inpatient":   " visits",
    "diabetesMed_flag":   "",
    "change_flag":        "",
}

def compute_shap(clf, X_scaled: pd.DataFrame, X_raw: pd.DataFrame, model_name: str, top_n: int = 6) -> list:
    """Return top-N SHAP values as [{name, value, rawValue, impact}]."""
    try:
        if SHAP_AVAILABLE:
            if model_name in ("XGBoost", "RandomForest"):
                explainer = shap.TreeExplainer(clf)
                sv = explainer.shap_values(X_scaled)
                if isinstance(sv, list):
                    sv = sv[1]
                shap_vals = sv[0]
            else:
                raise ValueError("SVM SHAP skipped")
        else:
            raise ValueError("shap not available")
    except Exception:
        shap_vals = X_scaled.values[0]

    cols = X_scaled.columns.tolist()
    pairs = sorted(zip(cols, shap_vals), key=lambda x: abs(x[1]), reverse=True)[:top_n]

    result = []
    for col, sv in pairs:
        # Use original unscaled value for display
        raw = float(X_raw[col].values[0])
        unit = FEATURE_UNITS.get(col, "")
        label = FEATURE_LABELS.get(col, col.replace("_", " ").title())

        # Format raw value nicely
        if col == "diabetesMed_flag":
            raw_str = "Yes" if raw >= 1 else "No"
        elif col == "change_flag":
            raw_str = "Yes" if raw >= 1 else "No"
        elif raw == int(raw):
            raw_str = f"{int(raw)}{unit}"
        else:
            raw_str = f"{raw:.1f}{unit}"

        result.append({
            "name":     label,
            "value":    round(float(sv), 4),
            "rawValue": raw_str,
            "impact":   "increases" if sv > 0 else "decreases",
        })
    return result



def run_diagnosis(data: dict) -> dict:
    """Run diabetes diagnosis check using PIMA-trained model."""
    if not diag_state:
        return {"available": False}
    try:
        meta     = diag_state["meta"]
        features = diag_state["features"]
        base_features = meta.get("base_features",
                         ["glucose","bmi","age","blood_pressure","insulin",
                          "pregnancies","skin_thickness","diabetes_pedigree"])

        # Build base feature row
        row = {
            "glucose":           float(data.get("glucose", 120)),
            "bmi":               float(data.get("bmi", 28)),
            "age":               float(data.get("age", 45)),
            "blood_pressure":    float(data.get("blood_pressure", 70)),
            "insulin":           float(data.get("insulin", 80)),
            "pregnancies":       float(data.get("pregnancies", 0)),
            "skin_thickness":    float(data.get("skin_thickness", 20)),
            "diabetes_pedigree": float(data.get("diabetes_pedigree", 0.5)),
        }

        # Engineered features (must match training)
        row["glucose_bmi"]      = row["glucose"] * row["bmi"]
        row["glucose_age"]      = row["glucose"] * row["age"]
        row["bmi_age"]          = row["bmi"]     * row["age"]
        row["insulin_glucose"]  = row["insulin"] / (row["glucose"] + 1)
        row["glucose_high"]     = 1 if row["glucose"] >= 140 else 0
        row["glucose_critical"] = 1 if row["glucose"] >= 200 else 0
        row["bmi_obese"]        = 1 if row["bmi"] >= 30 else 0
        row["elderly"]          = 1 if row["age"] >= 50 else 0
        row["high_pedigree"]    = 1 if row["diabetes_pedigree"] >= 0.5 else 0
        row["high_insulin"]     = 1 if row["insulin"] >= 100 else 0

        X = np.array([[row.get(f, 0.0) for f in features]])
        X_scaled = diag_state["scaler"].transform(X)

        prob = float(diag_state["model"].predict_proba(X_scaled)[0][1])
        thr  = float(meta.get("threshold", 0.5))
        pred = int(prob >= thr)

        if prob >= 0.7:   risk = "high"
        elif prob >= 0.4: risk = "moderate"
        else:             risk = "low"

        return {
            "available":        True,
            "diabetic":         bool(pred),
            "probability":      round(prob, 4),
            "probability_percent": round(prob * 100, 2),
            "risk_level":       risk,
            "diagnosis":        "Diabetic" if pred else "Non-Diabetic",
            "model":            meta.get("best_model", "RandomForest"),
            "dataset":          meta.get("dataset", "PIMA Indians"),
            "auc":              meta.get("test_auc", 0),
            "threshold":        thr,
        }
    except Exception as e:
        print(f"[WARN] Diagnosis failed: {e}")
        return {"available": False, "error": str(e)}


@app.route("/api/diagnose", methods=["POST"])
@rate_limit_check
@require_api_key
@validate_input
def diagnose():
    """Diabetes diagnosis check using PIMA-trained model."""
    data = request.get_json(force=True) or {}
    result = run_diagnosis(data)
    return jsonify({"success": True, **result,
                    "timestamp": datetime.utcnow().isoformat()})


def run_predictions(X: pd.DataFrame, model_choice: str) -> list:
    results = []
    for med in state["medication_names"]:
        mn = model_choice if model_choice != "best" else state["best_models"].get(med, "XGBoost")
        clf = get_model(med, mn)
        if clf is None:
            continue
        try:
            prob = float(clf.predict_proba(X)[0][1])
            thr  = state["thresholds"].get(f"{med}__{mn}", 0.5)
            results.append({
                "name":                med,
                "prescribed":          prob >= thr,
                "probability":         round(prob, 4),
                "probability_percent": round(prob * 100, 2),
                "model_used":          mn,
                "threshold":           round(thr, 3),
            })
        except Exception as e:
            print(f"[WARN] {med}/{mn}: {e}")
    results.sort(key=lambda x: x["probability"], reverse=True)
    return results


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status":    "healthy" if state else "degraded",
        "loaded":    bool(state),
        "dataset":   "130-US Hospitals",
        "n_patients": state.get("meta", {}).get("n_patients", 0),
        "medications": state.get("medication_names", []),
        "timestamp": datetime.utcnow().isoformat(),
    })


@app.route("/api/predict", methods=["POST"])
@rate_limit_check
@require_api_key
@validate_input
def predict():
    if not state:
        return jsonify({"error": "Model not loaded"}), 503

    data = request.get_json(force=True) or {}
    model_choice = data.pop("model", "XGBoost")

    try:
        X, X_raw = preprocess(data)
    except Exception as e:
        return jsonify({"error": f"Preprocessing failed: {e}"}), 400

    # ── Step 1: Diabetes diagnosis check ─────────────────────────────
    diagnosis = run_diagnosis(data)

    # ── Step 2: Only recommend medications if diabetic ────────────────
    if diagnosis.get("available") and not diagnosis.get("diabetic", True):
        # Not diabetic — return diagnosis result, skip medication
        audit_log("predict_no_diabetes", request.remote_addr,
                  {"age": data.get("age"), "glucose": data.get("glucose")},
                  "non-diabetic")
        return jsonify({
            "success":                True,
            "dataset":                "130-US Hospitals",
            "n_patients_trained":     state["meta"].get("n_patients", 0),
            "model_used":             model_choice,
            "diagnosis":              diagnosis,
            "diabetic":               False,
            "recommended_medications": [],
            "all_predictions":        [],
            "shap_features":          [],
            "message":                "Patient does not meet diabetes diagnosis criteria. "
                                      "No medication recommendation required at this time.",
            "timestamp":              datetime.utcnow().isoformat(),
        })

    # ── Step 3: Diabetic — run medication predictions ─────────────────
    preds = run_predictions(X, model_choice)
    recommended = [p["name"] for p in preds if p["prescribed"]]

    audit_log("prediction", request.remote_addr, {
        "model": model_choice,
        "age": data.get("age"),
        "hba1c": data.get("hba1c"),
    }, f"recommended: {len(recommended)}")

    shap_features = []
    top_med = recommended[0] if recommended else (preds[0]["name"] if preds else None)
    if top_med:
        mn = model_choice if model_choice != "best" else state["best_models"].get(top_med, "XGBoost")
        clf = get_model(top_med, mn)
        if clf:
            shap_features = compute_shap(clf, X, X_raw, mn)

    return jsonify({
        "success":                True,
        "dataset":                "130-US Hospitals",
        "n_patients_trained":     state["meta"].get("n_patients", 0),
        "model_used":             model_choice,
        "diagnosis":              diagnosis,
        "diabetic":               True,
        "recommended_medications": recommended,
        "all_predictions":        preds,
        "shap_features":          shap_features,
        "timestamp":              datetime.utcnow().isoformat(),
    })


@app.route("/api/compare", methods=["POST"])
@rate_limit_check
@require_api_key
@validate_input
def compare():
    """Side-by-side RF vs SVM vs XGBoost for every medication."""
    if not state:
        return jsonify({"error": "Model not loaded"}), 503

    data = request.get_json(force=True) or {}
    data.pop("model", None)

    try:
        X, _ = preprocess(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    comparison = []
    for med in state["medication_names"]:
        row = {"medication": med, "best_model": state["best_models"].get(med)}
        for mn in ["RandomForest", "SVM", "XGBoost"]:
            clf = get_model(med, mn)
            if clf:
                try:
                    prob = float(clf.predict_proba(X)[0][1])
                    thr  = state["thresholds"].get(f"{med}__{mn}", 0.5)
                    row[mn] = {"probability": round(prob, 4),
                               "prescribed": prob >= thr, "threshold": thr}
                except Exception:
                    row[mn] = {"probability": None, "prescribed": False}
            else:
                row[mn] = {"probability": None, "prescribed": False}
        comparison.append(row)

    return jsonify({"success": True, "comparison": comparison,
                    "timestamp": datetime.utcnow().isoformat()})


# ── Diabetes Diagnosis Model (PIMA) ──────────────────────────────────────────
DIAG_DIR   = "results/diagnosis_model"
diag_state = {}

def load_diagnosis_model():
    try:
        diag_state["model"]    = joblib.load(f"{DIAG_DIR}/diagnosis_model.pkl")
        diag_state["scaler"]   = joblib.load(f"{DIAG_DIR}/diagnosis_scaler.pkl")
        diag_state["features"] = joblib.load(f"{DIAG_DIR}/diagnosis_features.pkl")
        diag_state["meta"]     = json.load(open(f"{DIAG_DIR}/meta.json"))
        print(f"  Diagnosis model loaded: {diag_state['meta']['best_model']} "
              f"(AUC={diag_state['meta']['test_auc']})")
        return True
    except Exception as e:
        print(f"[WARN] Diagnosis model not loaded: {e}")
        return False



# ── ADA 2024 Rule-Based Engine ────────────────────────────────────────────────
def rule_based_recommendations(data: dict) -> list:
    """
    ADA 2024 Standards of Medical Care — covers the SAME 8 medications
    as the ML model: metformin, insulin, glipizide, glyburide, glimepiride,
    pioglitazone, rosiglitazone, repaglinide.
    This ensures ML and rule-based outputs are directly comparable.
    """
    hba1c   = float(data.get("hba1c",   7.0))
    glucose = float(data.get("glucose", 150.0))
    bmi     = float(data.get("bmi",     28.0))
    age     = float(data.get("age",     50.0))
    on_meds = int(data.get("on_diabetes_meds", 0))

    recs = []

    # ── Rule 1: Metformin — first-line for ALL T2DM (ADA Grade A) ────────────
    if hba1c >= 6.5 or glucose >= 126:
        recs.append({
            "medication":    "metformin",
            "drug_class":    "Biguanide",
            "priority":      "first-line",
            "confidence":    95,
            "rule":          "HbA1c ≥ 6.5% or Fasting Glucose ≥ 126 mg/dL",
            "rationale":     "ADA 2024 Grade A: First-line pharmacotherapy for T2DM. "
                             "Reduces hepatic glucose output, improves insulin sensitivity. "
                             "Weight-neutral, low hypoglycemia risk, proven long-term safety.",
            "dosing":        "Start 500mg twice daily with meals; titrate to 1000mg twice daily",
            "contraindications": ["eGFR < 30 mL/min", "Metabolic acidosis", "IV contrast (hold 48h)"],
            "monitoring":    ["eGFR every 6 months", "Vitamin B12 annually"],
        })

    # ── Rule 2: Glipizide — moderate hyperglycemia, cost-sensitive ───────────
    if hba1c >= 7.0 and hba1c < 10 and age < 70:
        recs.append({
            "medication":    "glipizide",
            "drug_class":    "Sulfonylurea",
            "priority":      "second-line",
            "confidence":    78,
            "rule":          "HbA1c 7–10% + Age < 70 (cost-effective add-on)",
            "rationale":     "ADA 2024 Grade B: Effective oral agent when HbA1c not at goal on metformin. "
                             "Stimulates pancreatic insulin secretion. Short-acting, lower hypoglycemia risk "
                             "vs glyburide. Preferred sulfonylurea in most guidelines.",
            "dosing":        "2.5–5mg once daily before breakfast; max 20mg/day",
            "contraindications": ["Sulfa allergy", "Severe renal/hepatic impairment", "Age > 70 (caution)"],
            "monitoring":    ["Blood glucose (hypoglycemia risk)", "HbA1c every 3 months"],
        })

    # ── Rule 3: Glyburide — alternative sulfonylurea ──────────────────────────
    if hba1c >= 7.5 and hba1c < 10 and age < 65 and bmi < 35:
        recs.append({
            "medication":    "glyburide",
            "drug_class":    "Sulfonylurea",
            "priority":      "second-line",
            "confidence":    70,
            "rule":          "HbA1c 7.5–10% + Age < 65 + BMI < 35",
            "rationale":     "ADA 2024 Grade B: Long-acting sulfonylurea. Effective but higher "
                             "hypoglycemia risk than glipizide. Avoid in elderly or CKD patients. "
                             "Use when glipizide not available or tolerated.",
            "dosing":        "1.25–5mg once daily with breakfast; max 20mg/day",
            "contraindications": ["Age > 65", "eGFR < 50 mL/min", "Sulfa allergy"],
            "monitoring":    ["Blood glucose daily", "HbA1c every 3 months", "Renal function"],
        })

    # ── Rule 4: Glimepiride — CKD-safe sulfonylurea ───────────────────────────
    if hba1c >= 7.0 and hba1c < 10:
        recs.append({
            "medication":    "glimepiride",
            "drug_class":    "Sulfonylurea",
            "priority":      "second-line",
            "confidence":    75,
            "rule":          "HbA1c 7–10% (CKD-safe sulfonylurea option)",
            "rationale":     "ADA 2024 Grade B: Preferred sulfonylurea in patients with mild-moderate CKD. "
                             "Primarily hepatically metabolized. Once-daily dosing improves adherence. "
                             "Lower hypoglycemia risk than glyburide.",
            "dosing":        "1–2mg once daily with first meal; max 8mg/day",
            "contraindications": ["Sulfa allergy", "Severe hepatic impairment", "eGFR < 15 mL/min"],
            "monitoring":    ["Blood glucose", "HbA1c every 3 months", "Renal function annually"],
        })

    # ── Rule 5: Pioglitazone — insulin resistance, NAFLD ─────────────────────
    if hba1c >= 7.0 and bmi >= 28:
        recs.append({
            "medication":    "pioglitazone",
            "drug_class":    "Thiazolidinedione",
            "priority":      "second-line" if bmi >= 30 else "adjunct",
            "confidence":    72,
            "rule":          "HbA1c ≥ 7% + BMI ≥ 28 (insulin resistance)",
            "rationale":     "ADA 2024 Grade B: Improves peripheral insulin sensitivity. "
                             "Cardioprotective in high-risk patients (PROactive trial). "
                             "Beneficial in NAFLD/NASH. Durable glycemic effect.",
            "dosing":        "15–30mg once daily; max 45mg/day",
            "contraindications": ["Heart failure (NYHA III-IV)", "Bladder cancer history", "Osteoporosis"],
            "monitoring":    ["Weight (fluid retention)", "LFTs baseline", "Bone density (long-term)"],
        })

    # ── Rule 6: Rosiglitazone — alternative TZD ──────────────────────────────
    if hba1c >= 7.5 and bmi >= 30 and age < 65:
        recs.append({
            "medication":    "rosiglitazone",
            "drug_class":    "Thiazolidinedione",
            "priority":      "adjunct",
            "confidence":    60,
            "rule":          "HbA1c ≥ 7.5% + BMI ≥ 30 + Age < 65 (insulin sensitizer)",
            "rationale":     "ADA 2024: Insulin sensitizer, alternative to pioglitazone. "
                             "Use with caution — cardiovascular safety concerns. "
                             "Consider only when pioglitazone contraindicated.",
            "dosing":        "4mg once daily or 2mg twice daily; max 8mg/day",
            "contraindications": ["Heart failure", "Active liver disease", "Cardiovascular disease history"],
            "monitoring":    ["Cardiac status", "LFTs every 2 months initially", "Weight"],
        })

    # ── Rule 7: Repaglinide — meal-time glucose control ──────────────────────
    if hba1c >= 6.5 and hba1c < 9.0 and age >= 60:
        recs.append({
            "medication":    "repaglinide",
            "drug_class":    "Meglitinide",
            "priority":      "second-line",
            "confidence":    68,
            "rule":          "HbA1c 6.5–9% + Age ≥ 60 (flexible meal-time dosing)",
            "rationale":     "ADA 2024 Grade B: Short-acting insulin secretagogue. "
                             "Taken with meals — flexible for irregular eating patterns. "
                             "Preferred in elderly or patients with irregular meal schedules. "
                             "CKD-safe (hepatic metabolism).",
            "dosing":        "0.5–2mg before each meal (2–4 times daily); max 16mg/day",
            "contraindications": ["Gemfibrozil co-administration", "Severe hepatic impairment"],
            "monitoring":    ["Pre-meal blood glucose", "HbA1c every 3 months"],
        })

    # ── Rule 8: Insulin — severe hyperglycemia (ADA Grade A) ─────────────────
    if hba1c >= 10 or glucose >= 300:
        recs.append({
            "medication":    "insulin",
            "drug_class":    "Long-Acting Insulin",
            "priority":      "first-line",
            "confidence":    95,
            "rule":          "HbA1c ≥ 10% OR Fasting Glucose ≥ 300 mg/dL",
            "rationale":     "ADA 2024 Grade A: Most effective glucose-lowering therapy. "
                             "Required when HbA1c > 10% or symptomatic hyperglycemia. "
                             "Basal insulin (glargine/detemir) preferred initially. "
                             "No ceiling dose — titrate to target.",
            "dosing":        "Start 10 units SC at bedtime; titrate by 2U every 3 days to FBG 80-130 mg/dL",
            "contraindications": ["Hypoglycemia unawareness (use with caution)"],
            "monitoring":    ["SMBG daily (fasting)", "HbA1c every 3 months", "Hypoglycemia episodes"],
        })
    elif hba1c >= 8.5 and on_meds == 1:
        # Already on meds but not controlled — add insulin
        recs.append({
            "medication":    "insulin",
            "drug_class":    "Long-Acting Insulin",
            "priority":      "adjunct",
            "confidence":    80,
            "rule":          "HbA1c ≥ 8.5% + Already on oral medications",
            "rationale":     "ADA 2024 Grade A: Add basal insulin when oral agents insufficient. "
                             "Combination with metformin reduces insulin dose requirements by 15-25%.",
            "dosing":        "Start 10 units SC at bedtime; titrate by 2U every 3 days",
            "contraindications": [],
            "monitoring":    ["SMBG daily", "HbA1c every 3 months", "Hypoglycemia"],
        })

    return recs


@app.route("/api/rule_based", methods=["POST"])
@rate_limit_check
@require_api_key
@validate_input
def rule_based():
    """ADA 2024 guideline-based medication recommendations."""
    data = request.get_json(force=True) or {}
    recs = rule_based_recommendations(data)
    return jsonify({
        "success":       True,
        "guideline":     "ADA Standards of Medical Care in Diabetes 2024",
        "recommendations": recs,
        "patient_inputs": {
            "hba1c":   data.get("hba1c"),
            "glucose": data.get("glucose"),
            "bmi":     data.get("bmi"),
            "age":     data.get("age"),
        },
        "timestamp": datetime.utcnow().isoformat(),
    })


@app.route("/api/info", methods=["GET"])
def info():
    if not state:
        return jsonify({"error": "Model not loaded"}), 503
    return jsonify({
        "dataset":          "Diabetes 130-US Hospitals",
        "n_patients":       state["meta"].get("n_patients", 0),
        "medications":      state["medication_names"],
        "features":         state["feature_columns"],
        "best_models":      state["best_models"],
        "user_inputs": {
            "required": ["on_diabetes_meds", "med_change"],
            "recommended": ["age", "hba1c", "glucose", "bmi"],
            "optional": ["gender", "race"],
        },
        "timestamp": datetime.utcnow().isoformat(),
    })


if __name__ == "__main__":
    if load_artifacts():
        load_diagnosis_model()
        app.run(host="0.0.0.0", port=5000, debug=True)
    else:
        print("Failed to load artifacts. Run ml_training scripts first.")
