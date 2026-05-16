"""
Step 2: Preprocess Diabetes 130-US Hospitals Dataset
Improvements over v1:
  - Add diagnosis category features from diag_1/2/3
  - Add interaction features: A1C×glucose, BMI×age, meds×stay
  - Encode admission/discharge type IDs
  - Retain more informative columns
"""
import os
import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

RAW_CSV = "data/diabetic_data.csv"
OUT_DIR = "data/preprocessed"
ART_DIR = "results/artifacts"

MEDICATION_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide",
    "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "examide",
    "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]


def range_to_midpoint(val):
    if pd.isna(val) or str(val).strip() in ("?", ""):
        return np.nan
    s = str(val).strip().strip("[]()")
    if "-" in s:
        parts = s.split("-")
        try:
            return (float(parts[0]) + float(parts[1])) / 2
        except ValueError:
            return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def a1c_to_numeric(val):
    mapping = {">8": 9.0, ">7": 7.5, "Norm": 5.5, "None": np.nan, "?": np.nan}
    return mapping.get(str(val).strip(), np.nan) if not pd.isna(val) else np.nan


def glucose_to_numeric(val):
    mapping = {">300": 350.0, ">200": 250.0, "Norm": 100.0, "None": np.nan, "?": np.nan}
    return mapping.get(str(val).strip(), np.nan) if not pd.isna(val) else np.nan


def med_to_binary(val):
    return 0 if str(val).strip() in ("No", "?", "nan") else 1


def diag_to_category(val):
    """Map ICD-9 code to broad disease category (0-9)."""
    try:
        v = str(val).strip()
        if v.startswith("V") or v.startswith("E"):
            return 0
        code = float(v)
        if 390 <= code <= 459 or code == 785:   return 1  # Circulatory
        if 460 <= code <= 519 or code == 786:   return 2  # Respiratory
        if 520 <= code <= 579 or code == 787:   return 3  # Digestive
        if 250 <= code <= 250.99:               return 4  # Diabetes
        if 800 <= code <= 999:                  return 5  # Injury
        if 710 <= code <= 739:                  return 6  # Musculoskeletal
        if 580 <= code <= 629 or code == 788:   return 7  # Genitourinary
        if 140 <= code <= 239:                  return 8  # Neoplasms
        return 9                                           # Other
    except (ValueError, TypeError):
        return 9


def preprocess():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(ART_DIR, exist_ok=True)

    print("=" * 70)
    print("PREPROCESSING v2: Diabetes 130-US Hospitals Dataset")
    print("=" * 70)

    df = pd.read_csv(RAW_CSV, low_memory=False)
    print(f"\n✓ Loaded raw data: {df.shape[0]:,} rows × {df.shape[1]} cols")
    df.replace("?", np.nan, inplace=True)

    # ── Numeric conversions ──────────────────────────────────────────────
    df["age_numeric"]     = df["age"].apply(range_to_midpoint)
    df["weight_numeric"]  = df["weight"].apply(range_to_midpoint)
    df["A1C_numeric"]     = df["A1Cresult"].apply(a1c_to_numeric)
    df["glucose_numeric"] = df["max_glu_serum"].apply(glucose_to_numeric)

    for col in ["age_numeric", "weight_numeric", "A1C_numeric", "glucose_numeric"]:
        df[col].fillna(df[col].median(), inplace=True)

    # ── Categorical ──────────────────────────────────────────────────────
    for col in ["gender", "race"]:
        df[col].fillna("Unknown", inplace=True)

    # ── Hospital stay numerics ───────────────────────────────────────────
    stay_cols = [
        "time_in_hospital", "num_lab_procedures", "num_procedures",
        "num_medications", "number_outpatient", "number_emergency",
        "number_inpatient", "number_diagnoses",
    ]
    for col in stay_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # ── Admission / discharge type IDs ───────────────────────────────────
    for col in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # ── Diagnosis categories ─────────────────────────────────────────────
    for d in ["diag_1", "diag_2", "diag_3"]:
        df[f"{d}_cat"] = df[d].apply(diag_to_category)

    # ── Change flags for key medications ────────────────────────────────
    # "change" column: Ch=1, No=0
    df["change_flag"] = (df["change"].astype(str).str.strip() == "Ch").astype(int)
    # diabetesMed: Yes=1, No=0
    df["diabetesMed_flag"] = (df["diabetesMed"].astype(str).str.strip() == "Yes").astype(int)

    # ── Feature matrix ───────────────────────────────────────────────────
    FEATURE_COLS = [
        # Core biomarkers
        "age_numeric", "weight_numeric", "A1C_numeric", "glucose_numeric",
        # Demographics
        "gender", "race",
        # Hospital stay
        "time_in_hospital", "num_lab_procedures", "num_procedures",
        "num_medications", "number_outpatient", "number_emergency",
        "number_inpatient", "number_diagnoses",
        # Admission context
        "admission_type_id", "discharge_disposition_id", "admission_source_id",
        # Diagnosis categories
        "diag_1_cat", "diag_2_cat", "diag_3_cat",
        # Flags
        "change_flag", "diabetesMed_flag",
    ]

    existing_features = [c for c in FEATURE_COLS if c in df.columns]
    X = df[existing_features].copy()

    # Encode categoricals
    label_encoders = {}
    for col in X.select_dtypes(include="object").columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
        print(f"  Encoded '{col}': {len(le.classes_)} classes")

    X = X.astype(float)

    # ── Interaction features ─────────────────────────────────────────────
    X["A1C_x_glucose"]   = X["A1C_numeric"]    * X["glucose_numeric"]
    X["bmi_x_age"]       = X["weight_numeric"] * X["age_numeric"]
    X["meds_x_stay"]     = X["num_medications"] * X["time_in_hospital"]
    X["lab_per_day"]     = X["num_lab_procedures"] / (X["time_in_hospital"] + 1)
    X["inpatient_ratio"] = X["number_inpatient"] / (X["number_diagnoses"] + 1)

    final_features = list(X.columns)
    print(f"\n✓ Total features after engineering: {len(final_features)}")

    # Scale
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=final_features, index=X.index)

    # ── Medication targets ───────────────────────────────────────────────
    existing_meds = [m for m in MEDICATION_COLS if m in df.columns]
    med_targets = pd.DataFrame(index=df.index)
    for med in existing_meds:
        med_targets[med] = df[med].apply(med_to_binary)

    rates = med_targets.mean()
    valid_meds = rates[rates >= 0.01].index.tolist()
    med_targets = med_targets[valid_meds]
    print(f"✓ Medications kept (≥1% rate): {len(valid_meds)}")
    for m in valid_meds:
        print(f"  {m}: {rates[m]*100:.1f}%")

    # ── Save ─────────────────────────────────────────────────────────────
    X_scaled.to_csv(f"{OUT_DIR}/features.csv", index=False)
    med_targets.to_csv(f"{OUT_DIR}/medication_targets.csv", index=False)

    joblib.dump(label_encoders,  f"{ART_DIR}/label_encoders.pkl")
    joblib.dump(scaler,          f"{ART_DIR}/scaler.pkl")
    joblib.dump(final_features,  f"{ART_DIR}/feature_columns.pkl")
    joblib.dump(valid_meds,      f"{ART_DIR}/medication_names.pkl")

    meta = {
        "n_patients":       int(len(X_scaled)),
        "feature_columns":  final_features,
        "medication_names": valid_meds,
    }
    with open(f"{ART_DIR}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n✓ Features  → {OUT_DIR}/features.csv  {X_scaled.shape}")
    print(f"✓ Targets   → {OUT_DIR}/medication_targets.csv  {med_targets.shape}")
    print(f"✓ Artifacts → {ART_DIR}/")
    print("\nNext: python ml_training/3_train_models.py")


if __name__ == "__main__":
    preprocess()
