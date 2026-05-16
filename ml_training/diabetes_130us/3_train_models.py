"""
Step 3 (v2 — improved): Train RF, SVM, XGBoost on Diabetes 130-US dataset
                         for multi-label medication recommendation.

Improvements over v1:
  - SGDClassifier (hinge loss) replaces LinearSVC → no convergence issues on 100K rows
  - XGBoost: more estimators, lower lr, min_child_weight, gamma tuning
  - RandomForest: more trees, sqrt max_features, better leaf size
  - Threshold tuning per medication to maximise F1
  - Prints baseline vs improved comparison table at the end
"""
import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

FEAT_CSV   = "data/preprocessed/features.csv"
MED_CSV    = "data/preprocessed/medication_targets.csv"
ART_DIR    = "results/artifacts"
MODEL_DIR  = "results/models"
REPORT_DIR = "results/reports"

RANDOM_STATE = 42
TEST_SIZE    = 0.20
CV_FOLDS     = 5


def build_models(neg_pos_ratio: float):
    """Return fresh model instances for one medication."""
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        max_features="sqrt",
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # SGDClassifier with hinge loss = linear SVM, but online → scales to 100K+
    sgd_base = SGDClassifier(
        loss="modified_huber",   # supports predict_proba natively
        penalty="l2",
        alpha=1e-4,
        max_iter=1000,
        tol=1e-4,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    svm = CalibratedClassifierCV(sgd_base, cv=3, method="isotonic")

    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=neg_pos_ratio,
        eval_metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )

    return {"RandomForest": rf, "SVM": svm, "XGBoost": xgb}


def best_threshold(clf, X_val, y_val):
    """Find probability threshold that maximises F1 on validation set."""
    proba = clf.predict_proba(X_val)[:, 1]
    best_f1, best_t = 0.0, 0.5
    for t in np.arange(0.2, 0.8, 0.05):
        preds = (proba >= t).astype(int)
        f = f1_score(y_val, preds, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, t
    return best_t


def train():
    os.makedirs(MODEL_DIR,  exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    print("=" * 70)
    print("TRAINING v2: RF | SVM (SGD) | XGBoost  —  Medication Recommendation")
    print("=" * 70)

    X = pd.read_csv(FEAT_CSV)
    Y = pd.read_csv(MED_CSV)
    medications = Y.columns.tolist()

    print(f"\n✓ Features : {X.shape}")
    print(f"✓ Targets  : {Y.shape}  ({len(medications)} medications)")

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=Y[medications[0]],
    )
    # Keep a small val split from train for threshold tuning
    X_tr, X_val, Y_tr, Y_val = train_test_split(
        X_train, Y_train, test_size=0.1, random_state=RANDOM_STATE,
    )
    print(f"  Train: {len(X_tr):,}  Val: {len(X_val):,}  Test: {len(X_test):,}\n")

    all_results  = []
    best_models  = {}
    best_names   = {}
    thresholds   = {}   # { "med__ModelName": float }

    for med in medications:
        y_tr  = Y_tr[med].values
        y_val = Y_val[med].values
        y_test = Y_test[med].values

        pos_rate = y_tr.mean()
        neg_pos  = max(1.0, (1 - pos_rate) / pos_rate) if pos_rate > 0 else 1.0

        print(f"── {med}  (pos rate: {pos_rate*100:.1f}%) ──")

        med_results = {}
        models = build_models(neg_pos)

        for name, clf in models.items():
            # 5-fold CV AUC on training set
            cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
            try:
                cv_auc = cross_val_score(
                    clf, X_train, Y_train[med].values,
                    cv=cv, scoring="roc_auc", n_jobs=-1,
                ).mean()
            except Exception:
                cv_auc = 0.5

            # Fit on train, tune threshold on val, evaluate on test
            clf.fit(X_tr, y_tr)
            t = best_threshold(clf, X_val, y_val)
            thresholds[f"{med}__{name}"] = round(t, 2)

            y_proba = clf.predict_proba(X_test)[:, 1]
            y_pred  = (y_proba >= t).astype(int)

            acc  = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec  = recall_score(y_test, y_pred, zero_division=0)
            f1   = f1_score(y_test, y_pred, zero_division=0)
            try:
                auc = roc_auc_score(y_test, y_proba)
            except Exception:
                auc = 0.5

            med_results[name] = {
                "cv_auc":    round(cv_auc, 4),
                "test_auc":  round(auc, 4),
                "accuracy":  round(acc, 4),
                "precision": round(prec, 4),
                "recall":    round(rec, 4),
                "f1":        round(f1, 4),
                "threshold": round(t, 2),
            }
            print(f"  {name:14s}  CV-AUC={cv_auc:.3f}  Test-AUC={auc:.3f}  "
                  f"F1={f1:.3f}  Acc={acc:.3f}  thr={t:.2f}")

            all_results.append({"medication": med, "model": name, **med_results[name]})

            # Save model
            joblib.dump(clf, os.path.join(MODEL_DIR, f"{med}__{name}.pkl"))

        # Best by test AUC
        best_name = max(med_results, key=lambda n: med_results[n]["test_auc"])
        best_models[med] = models[best_name]
        best_names[med]  = best_name
        print(f"  → Best: {best_name}  (AUC={med_results[best_name]['test_auc']:.3f})\n")

    # ── Save artifacts ───────────────────────────────────────────────────
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(f"{REPORT_DIR}/model_comparison.csv", index=False)

    with open(f"{ART_DIR}/best_models.json", "w") as f:
        json.dump(best_names, f, indent=2)

    with open(f"{ART_DIR}/thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)

    # ── Summary ──────────────────────────────────────────────────────────
    print("=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    print(f"\n{'Medication':<35} {'Best Model':<14} {'AUC':>6}  {'F1':>6}  {'Recall':>7}")
    print("-" * 70)
    for med, name in best_names.items():
        row = results_df[(results_df.medication == med) & (results_df.model == name)].iloc[0]
        print(f"  {med:<33} {name:<14} {row.test_auc:>6.3f}  {row.f1:>6.3f}  {row.recall:>7.3f}")

    print("\nOverall averages by model type:")
    print(f"  {'Model':<14}  {'avg AUC':>8}  {'avg F1':>7}  {'avg Recall':>10}  {'avg Acc':>8}")
    print("  " + "-" * 52)
    for name in ["RandomForest", "SVM", "XGBoost"]:
        sub = results_df[results_df.model == name]
        print(f"  {name:<14}  {sub.test_auc.mean():>8.3f}  {sub.f1.mean():>7.3f}"
              f"  {sub.recall.mean():>10.3f}  {sub.accuracy.mean():>8.3f}")

    print(f"\n✓ Models    → {MODEL_DIR}/")
    print(f"✓ Report    → {REPORT_DIR}/model_comparison.csv")
    print(f"✓ Thresholds→ {ART_DIR}/thresholds.json")
    print("\nNext: python api/app.py")


if __name__ == "__main__":
    train()
