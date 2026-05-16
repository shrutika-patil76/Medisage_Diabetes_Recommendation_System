"""
NHANES Pipeline Step 2: Preprocess NHANES data for medication recommendation
Target: predict which diabetes medications a patient is on
  - insulin_use      (DIQ050 = 1)
  - oral_diabetes_med (DIQ070 = 1)
  - metformin        (from RXQ or DIQ)
  - bp_medication    (BPQ050A = 1)

Features engineered:
  - age, gender, race/ethnicity
  - HbA1c (LBXGH), fasting glucose (LBXGLU)
  - BMI (BMXBMI), weight (BMXWT)
  - systolic/diastolic BP (BPXSY1, BPXDI1)
  - total cholesterol (LBXTC), HDL (LBDHDD)
  - diabetes duration (estimated from DIQ160/DIQ170)
  - interaction features
"""
import os, json, warnings
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
warnings.filterwarnings("ignore")

RAW   = "data/nhanes/nhanes_raw.csv"
OUT   = "data/nhanes/preprocessed"
ART   = "results/nhanes_artifacts"
os.makedirs(OUT, exist_ok=True)
os.makedirs(ART, exist_ok=True)


def preprocess():
    print("="*60)
    print("NHANES Preprocessing")
    print("="*60)

    df = pd.read_csv(RAW, low_memory=False)
    print(f"\nRaw: {df.shape[0]:,} rows x {df.shape[1]} cols")

    # ── Filter to diabetic patients only ─────────────────────────────
    # DIQ010: Doctor told you have diabetes? 1=Yes, 2=No, 3=Borderline
    if "DIQ010" in df.columns:
        df = df[df["DIQ010"].isin([1, 3])].copy()
        print(f"Diabetic/borderline patients: {len(df):,}")
    else:
        print("DIQ010 not found - using all patients")

    # ── Age ───────────────────────────────────────────────────────────
    age_col = next((c for c in ["RIDAGEYR","RIDAGEMN"] if c in df.columns), None)
    if age_col:
        df["age"] = pd.to_numeric(df[age_col], errors="coerce")
        df = df[df["age"] >= 18].copy()
        print(f"Adults (18+): {len(df):,}")

    # ── Gender ────────────────────────────────────────────────────────
    if "RIAGENDR" in df.columns:
        df["gender"] = df["RIAGENDR"].map({1: "Male", 2: "Female"}).fillna("Unknown")

    # ── Race/Ethnicity ────────────────────────────────────────────────
    race_col = next((c for c in ["RIDRETH3","RIDRETH1"] if c in df.columns), None)
    if race_col:
        race_map = {1:"Mexican American", 2:"Other Hispanic", 3:"Non-Hispanic White",
                    4:"Non-Hispanic Black", 6:"Non-Hispanic Asian", 7:"Other"}
        df["race"] = df[race_col].map(race_map).fillna("Other")

    # ── HbA1c ─────────────────────────────────────────────────────────
    if "LBXGH" in df.columns:
        df["hba1c"] = pd.to_numeric(df["LBXGH"], errors="coerce")

    # ── Fasting Glucose ───────────────────────────────────────────────
    glu_col = next((c for c in ["LBXGLU","LBDGLUSI"] if c in df.columns), None)
    if glu_col:
        df["glucose"] = pd.to_numeric(df[glu_col], errors="coerce")
        # Convert mmol/L to mg/dL if needed
        if df["glucose"].median() < 30:
            df["glucose"] = df["glucose"] * 18.0

    # ── BMI ───────────────────────────────────────────────────────────
    if "BMXBMI" in df.columns:
        df["bmi"] = pd.to_numeric(df["BMXBMI"], errors="coerce")

    # ── Weight ────────────────────────────────────────────────────────
    if "BMXWT" in df.columns:
        df["weight_kg"] = pd.to_numeric(df["BMXWT"], errors="coerce")

    # ── Blood Pressure ────────────────────────────────────────────────
    for col, new in [("BPXSY1","bp_systolic"),("BPXDI1","bp_diastolic")]:
        if col in df.columns:
            df[new] = pd.to_numeric(df[col], errors="coerce")

    # ── Cholesterol ───────────────────────────────────────────────────
    if "LBXTC" in df.columns:
        df["total_cholesterol"] = pd.to_numeric(df["LBXTC"], errors="coerce")
    hdl_col = next((c for c in ["LBDHDD","LBDHDL"] if c in df.columns), None)
    if hdl_col:
        df["hdl"] = pd.to_numeric(df[hdl_col], errors="coerce")

    # ── Medication targets ────────────────────────────────────────────
    targets = {}

    # Insulin use
    if "DIQ050" in df.columns:
        targets["insulin"] = (pd.to_numeric(df["DIQ050"], errors="coerce") == 1).astype(int)

    # Oral diabetes medication
    if "DIQ070" in df.columns:
        targets["oral_diabetes_med"] = (pd.to_numeric(df["DIQ070"], errors="coerce") == 1).astype(int)

    # Blood pressure medication
    if "BPQ050A" in df.columns:
        targets["bp_medication"] = (pd.to_numeric(df["BPQ050A"], errors="coerce") == 1).astype(int)

    # Cholesterol medication
    if "BPQ100D" in df.columns:
        targets["cholesterol_med"] = (pd.to_numeric(df["BPQ100D"], errors="coerce") == 1).astype(int)

    if not targets:
        print("WARNING: No medication target columns found!")
        print("Available columns:", [c for c in df.columns if "DIQ" in c or "BPQ" in c])

    # ── Feature columns ───────────────────────────────────────────────
    FEATURE_COLS = ["age","gender","race","hba1c","glucose","bmi",
                    "weight_kg","bp_systolic","bp_diastolic",
                    "total_cholesterol","hdl"]
    existing = [c for c in FEATURE_COLS if c in df.columns]
    print(f"\nFeature columns available: {existing}")

    X = df[existing].copy()

    # Fill missing numerics with median
    num_cols = X.select_dtypes(include=np.number).columns
    for col in num_cols:
        med = X[col].median()
        X[col] = X[col].fillna(med)
        print(f"  {col}: median={med:.2f}, missing filled")

    # Encode categoricals
    label_encoders = {}
    for col in X.select_dtypes(include="object").columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
        print(f"  Encoded {col}: {len(le.classes_)} classes")

    X = X.astype(float)

    # Interaction features
    if "hba1c" in X.columns and "glucose" in X.columns:
        X["hba1c_x_glucose"] = X["hba1c"] * X["glucose"]
    if "bmi" in X.columns and "age" in X.columns:
        X["bmi_x_age"] = X["bmi"] * X["age"]
    if "bp_systolic" in X.columns and "bp_diastolic" in X.columns:
        X["pulse_pressure"] = X["bp_systolic"] - X["bp_diastolic"]

    final_features = list(X.columns)
    print(f"\nTotal features: {len(final_features)}")

    # Scale
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=final_features, index=X.index)

    # Build target DataFrame
    Y = pd.DataFrame(index=df.index)
    for med, series in targets.items():
        Y[med] = series.values
        rate = series.mean()
        print(f"  Target {med}: {rate*100:.1f}% positive")

    # Drop rows where all targets are NaN
    Y = Y.fillna(0).astype(int)

    # Align
    X_scaled = X_scaled.loc[Y.index]

    print(f"\nFinal dataset: {X_scaled.shape[0]:,} patients, {X_scaled.shape[1]} features, {Y.shape[1]} targets")

    # Save
    X_scaled.to_csv(f"{OUT}/features.csv", index=False)
    Y.to_csv(f"{OUT}/targets.csv", index=False)

    joblib.dump(label_encoders, f"{ART}/label_encoders.pkl")
    joblib.dump(scaler,         f"{ART}/scaler.pkl")
    joblib.dump(final_features, f"{ART}/feature_columns.pkl")
    joblib.dump(list(Y.columns),f"{ART}/medication_names.pkl")

    meta = {
        "n_patients":       int(len(X_scaled)),
        "feature_columns":  final_features,
        "medication_names": list(Y.columns),
        "dataset":          "NHANES 2013-2018",
        "cycles":           ["2013-2014","2015-2016","2017-2018"],
    }
    with open(f"{ART}/meta.json","w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved to {OUT}/ and {ART}/")
    print("Next: python ml_training/nhanes/3_train_nhanes.py")
    return X_scaled, Y


if __name__ == "__main__":
    preprocess()
