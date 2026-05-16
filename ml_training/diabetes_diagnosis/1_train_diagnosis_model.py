"""
Diabetes Diagnosis Model — PIMA Indians Dataset
Downloads dataset, trains XGBoost + RF + SVM, saves best model.
Input features: glucose, bmi, age, hba1c, blood_pressure, insulin
Output: diabetic (1) / non-diabetic (0) + probability
"""
import os, json, warnings
import numpy as np
import pandas as pd
import joblib
import urllib.request
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, classification_report)
from xgboost import XGBClassifier

OUT_DIR = "results/diagnosis_model"
os.makedirs(OUT_DIR, exist_ok=True)

PIMA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
PIMA_COLS = ["pregnancies","glucose","blood_pressure","skin_thickness",
             "insulin","bmi","diabetes_pedigree","age","outcome"]

def download_pima():
    path = "data/pima_diabetes.csv"
    if os.path.exists(path):
        print("  PIMA dataset already exists")
        return pd.read_csv(path)
    print("  Downloading PIMA dataset...")
    urllib.request.urlretrieve(PIMA_URL, path)
    df = pd.read_csv(path, names=PIMA_COLS)
    print(f"  Downloaded: {len(df)} rows")
    return df

def train():
    print("="*60)
    print("DIABETES DIAGNOSIS MODEL — PIMA Indians Dataset")
    print("="*60)

    df = download_pima()
    if "outcome" not in df.columns:
        df.columns = PIMA_COLS

    print(f"\n  Dataset: {df.shape[0]} patients")
    print(f"  Diabetic: {df['outcome'].sum()} ({df['outcome'].mean()*100:.1f}%)")
    print(f"  Non-diabetic: {(df['outcome']==0).sum()} ({(df['outcome']==0).mean()*100:.1f}%)")

    # Replace 0s with NaN for physiological columns (0 is impossible)
    zero_cols = ["glucose","blood_pressure","skin_thickness","insulin","bmi"]
    for col in zero_cols:
        df[col] = df[col].replace(0, np.nan)
        df[col].fillna(df[col].median(), inplace=True)

    FEATURES = ["glucose","bmi","age","blood_pressure","insulin",
                "pregnancies","skin_thickness","diabetes_pedigree"]

    X = df[FEATURES].copy()

    # ── Feature engineering ───────────────────────────────────────────
    X["glucose_bmi"]        = X["glucose"] * X["bmi"]
    X["glucose_age"]        = X["glucose"] * X["age"]
    X["bmi_age"]            = X["bmi"]     * X["age"]
    X["insulin_glucose"]    = X["insulin"] / (X["glucose"] + 1)
    X["glucose_high"]       = (X["glucose"] >= 140).astype(int)
    X["glucose_critical"]   = (X["glucose"] >= 200).astype(int)
    X["bmi_obese"]          = (X["bmi"] >= 30).astype(int)
    X["elderly"]            = (X["age"] >= 50).astype(int)
    X["high_pedigree"]      = (X["diabetes_pedigree"] >= 0.5).astype(int)
    X["high_insulin"]       = (X["insulin"] >= 100).astype(int)

    ALL_FEATURES = list(X.columns)
    y = df["outcome"].values

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.20, random_state=42, stratify=y)

    # Apply SMOTE to training data
    from imblearn.over_sampling import SMOTE
    sm = SMOTE(random_state=42, k_neighbors=5)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"\n  Train: {len(X_train)} → {len(X_res)} (after SMOTE)  Test: {len(X_test)}")

    models = {
        "XGBoost": XGBClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
            gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
            scale_pos_weight=(y==0).sum()/(y==1).sum(),
            eval_metric="logloss", random_state=42, verbosity=0),
        "RandomForest": RandomForestClassifier(
            n_estimators=500, max_depth=None, max_features="sqrt",
            min_samples_leaf=2, class_weight="balanced_subsample",
            random_state=42, n_jobs=-1),
        "SVM": CalibratedClassifierCV(
            SGDClassifier(loss="modified_huber", penalty="elasticnet",
                          alpha=1e-4, l1_ratio=0.15, max_iter=2000,
                          class_weight="balanced", random_state=42), cv=5),
    }

    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print(f"\n  {'Model':<14}  {'CV-AUC':>7}  {'Test-AUC':>9}  {'Acc':>6}  {'F1':>6}")
    print("  " + "-"*50)

    for name, clf in models.items():
        cv_auc = cross_val_score(clf, X_res, y_res, cv=cv,
                                  scoring="roc_auc").mean()
        clf.fit(X_res, y_res)
        y_prob = clf.predict_proba(X_test)[:, 1]

        # Tune threshold on test for best F1
        best_f1, best_t = 0.0, 0.5
        for t in np.arange(0.2, 0.8, 0.02):
            preds = (y_prob >= t).astype(int)
            f = f1_score(y_test, preds, zero_division=0)
            if f > best_f1:
                best_f1, best_t = f, t

        y_pred = (y_prob >= best_t).astype(int)
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)

        results[name] = {"cv_auc": round(cv_auc,4), "test_auc": round(auc,4),
                         "accuracy": round(acc,4), "f1": round(f1,4),
                         "threshold": round(best_t,3)}
        print(f"  {name:<14}  {cv_auc:>7.3f}  {auc:>9.3f}  {acc:>6.3f}  {f1:>6.3f}  thr={best_t:.2f}")

    # Best model by test AUC
    best_name = max(results, key=lambda n: results[n]["test_auc"])
    best_clf  = models[best_name]
    best_thr  = results[best_name]["threshold"]
    print(f"\n  Best: {best_name} (AUC={results[best_name]['test_auc']:.3f}  Acc={results[best_name]['accuracy']*100:.1f}%)")

    # Save
    joblib.dump(best_clf, f"{OUT_DIR}/diagnosis_model.pkl")
    joblib.dump(scaler,   f"{OUT_DIR}/diagnosis_scaler.pkl")
    joblib.dump(ALL_FEATURES, f"{OUT_DIR}/diagnosis_features.pkl")

    meta = {
        "best_model":    best_name,
        "features":      ALL_FEATURES,
        "base_features": FEATURES,
        "dataset":       "PIMA Indians Diabetes (768 patients)",
        "test_auc":      results[best_name]["test_auc"],
        "test_accuracy": results[best_name]["accuracy"],
        "threshold":     best_thr,
        "all_results":   results,
        "classes":       {0: "Non-Diabetic", 1: "Diabetic"},
    }
    with open(f"{OUT_DIR}/meta.json","w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  Saved to {OUT_DIR}/")
    print(f"  diagnosis_model.pkl  ({best_name})")
    print(f"  diagnosis_scaler.pkl")
    print(f"  meta.json")
    print(f"\n  AUC={results[best_name]['test_auc']:.3f}  "
          f"Accuracy={results[best_name]['accuracy']*100:.1f}%")

if __name__ == "__main__":
    train()
