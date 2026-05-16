"""
Step 5: Improved Training with SMOTE + Tuned Hyperparameters
Addresses class imbalance using SMOTE on training data only.

Strategy per medication:
  - ratio < 5:1  → class_weight only (mild imbalance)
  - ratio 5-20:1 → SMOTE to 30% minority ratio
  - ratio > 20:1 → SMOTE to 20% minority ratio + aggressive class weights

Saves to:
  results/models_improved/   — new model files
  results/reports/model_comparison_improved.csv
  results/artifacts/best_models_improved.json
  results/artifacts/thresholds_improved.json
"""

import os, json, warnings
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
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek

warnings.filterwarnings("ignore")

FEAT_CSV   = "data/preprocessed/features.csv"
MED_CSV    = "data/preprocessed/medication_targets.csv"
ART_DIR    = "results/artifacts"
MODEL_DIR  = "results/models_improved"
REPORT_DIR = "results/reports"
RANDOM_STATE = 42
TEST_SIZE    = 0.20
CV_FOLDS     = 5

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


def get_smote_strategy(pos_rate: float):
    """Return SMOTE sampling_strategy based on imbalance ratio."""
    ratio = (1 - pos_rate) / pos_rate if pos_rate > 0 else 999
    if ratio <= 4:
        return None          # mild — no SMOTE needed
    elif ratio <= 20:
        return 0.40          # target 40% minority
    else:
        return 0.30          # severe — target 30% minority


def apply_resampling(X_tr, y_tr, pos_rate: float):
    strategy = get_smote_strategy(pos_rate)
    if strategy is None:
        return X_tr, y_tr, "none"
    try:
        # SMOTETomek: SMOTE + Tomek link cleaning (removes borderline majority)
        resampler = SMOTETomek(
            smote=SMOTE(
                sampling_strategy=strategy,
                k_neighbors=min(5, int(y_tr.sum()) - 1),
                random_state=RANDOM_STATE,
            ),
            random_state=RANDOM_STATE,
        )
        X_res, y_res = resampler.fit_resample(X_tr, y_tr)
        new_ratio = (y_res == 0).sum() / max((y_res == 1).sum(), 1)
        return X_res, y_res, f"SMOTETomek→{new_ratio:.1f}:1"
    except Exception as e:
        print(f"    [WARN] SMOTETomek failed ({e}), falling back to SMOTE")
        try:
            sm = SMOTE(
                sampling_strategy=strategy,
                k_neighbors=min(5, int(y_tr.sum()) - 1),
                random_state=RANDOM_STATE,
            )
            X_res, y_res = sm.fit_resample(X_tr, y_tr)
            new_ratio = (y_res == 0).sum() / max((y_res == 1).sum(), 1)
            return X_res, y_res, f"SMOTE→{new_ratio:.1f}:1"
        except Exception as e2:
            print(f"    [WARN] SMOTE also failed ({e2}), using original")
            return X_tr, y_tr, "none"


def build_models(neg_pos_ratio: float):
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,          # let trees grow fully
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",   # per-tree balancing
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    sgd = SGDClassifier(
        loss="modified_huber",
        penalty="elasticnet",    # L1+L2 for better sparsity
        alpha=5e-5,
        l1_ratio=0.15,
        max_iter=2000,
        tol=1e-4,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    svm = CalibratedClassifierCV(sgd, cv=3, method="isotonic")

    xgb = XGBClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        gamma=0.05,
        reg_alpha=0.05,
        reg_lambda=1.0,
        scale_pos_weight=neg_pos_ratio,
        eval_metric="aucpr",     # area under PR curve — better for imbalance
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )
    return {"RandomForest": rf, "SVM": svm, "XGBoost": xgb}


def best_threshold(clf, X_val, y_val):
    proba = clf.predict_proba(X_val)[:, 1]
    best_f1, best_t = 0.0, 0.5
    for t in np.arange(0.15, 0.85, 0.025):
        preds = (proba >= t).astype(int)
        f = f1_score(y_val, preds, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, t
    return round(best_t, 3)


def train():
    print("=" * 70)
    print("IMPROVED TRAINING: SMOTE + Tuned RF | SVM | XGBoost")
    print("=" * 70)

    X = pd.read_csv(FEAT_CSV)
    Y = pd.read_csv(MED_CSV)
    medications = Y.columns.tolist()

    print(f"\n  Features : {X.shape}")
    print(f"  Targets  : {Y.shape}  ({len(medications)} medications)\n")

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=Y[medications[0]],
    )
    X_tr, X_val, Y_tr, Y_val = train_test_split(
        X_train, Y_train, test_size=0.10, random_state=RANDOM_STATE,
    )
    print(f"  Train: {len(X_tr):,}  Val: {len(X_val):,}  Test: {len(X_test):,}\n")

    all_results = []
    best_names  = {}
    thresholds  = {}

    for med in medications:
        y_tr   = Y_tr[med].values
        y_val  = Y_val[med].values
        y_test = Y_test[med].values

        pos_rate = y_tr.mean()
        neg_pos  = max(1.0, (1 - pos_rate) / pos_rate) if pos_rate > 0 else 1.0
        orig_ratio = f"{neg_pos:.1f}:1"

        # Apply SMOTE to training split only
        X_res, y_res, resample_info = apply_resampling(X_tr, y_tr, pos_rate)

        print(f"── {med}  (pos={pos_rate*100:.1f}%  orig={orig_ratio}  resampling={resample_info}) ──")

        med_results = {}
        models = build_models(neg_pos)

        for name, clf in models.items():
            # CV on resampled training data
            cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
            try:
                cv_auc = cross_val_score(
                    clf, X_res, y_res, cv=cv, scoring="roc_auc", n_jobs=-1,
                ).mean()
            except Exception:
                cv_auc = 0.5

            clf.fit(X_res, y_res)
            t = best_threshold(clf, X_val, y_val)
            thresholds[f"{med}__{name}"] = t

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
                "cv_auc": round(cv_auc, 4), "test_auc": round(auc, 4),
                "accuracy": round(acc, 4),  "precision": round(prec, 4),
                "recall": round(rec, 4),    "f1": round(f1, 4),
                "threshold": t,
            }
            print(f"  {name:<14}  CV-AUC={cv_auc:.3f}  Test-AUC={auc:.3f}  "
                  f"F1={f1:.3f}  Acc={acc:.3f}  thr={t:.3f}")

            all_results.append({"medication": med, "model": name, **med_results[name]})
            joblib.dump(clf, os.path.join(MODEL_DIR, f"{med}__{name}.pkl"))

        best_name = max(med_results, key=lambda n: med_results[n]["test_auc"])
        best_names[med] = best_name
        print(f"  → Best: {best_name}  (AUC={med_results[best_name]['test_auc']:.3f})\n")

    # Save
    df = pd.DataFrame(all_results)
    df.to_csv(f"{REPORT_DIR}/model_comparison_improved.csv", index=False)
    with open(f"{ART_DIR}/best_models_improved.json", "w") as f:
        json.dump(best_names, f, indent=2)
    with open(f"{ART_DIR}/thresholds_improved.json", "w") as f:
        json.dump(thresholds, f, indent=2)

    # ── Summary ──────────────────────────────────────────────────────────
    print("=" * 70)
    print("IMPROVED RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n  {'Medication':<22} {'Best':<14} {'AUC':>6}  {'F1':>6}  {'Recall':>7}  {'Acc':>7}")
    print("  " + "-" * 65)
    for med, name in best_names.items():
        row = df[(df.medication == med) & (df.model == name)].iloc[0]
        print(f"  {med:<22} {name:<14} {row.test_auc:>6.3f}  "
              f"{row.f1:>6.3f}  {row.recall:>7.3f}  {row.accuracy:>7.3f}")

    print("\n  Overall averages by model:")
    print(f"  {'Model':<14}  {'AUC':>6}  {'F1':>6}  {'Recall':>7}  {'Acc':>7}")
    print("  " + "-" * 48)
    for name in ["RandomForest", "SVM", "XGBoost"]:
        sub = df[df.model == name]
        print(f"  {name:<14}  {sub.test_auc.mean():>6.3f}  {sub.f1.mean():>6.3f}  "
              f"{sub.recall.mean():>7.3f}  {sub.accuracy.mean():>7.3f}")

    print(f"\n  Models    → {MODEL_DIR}/")
    print(f"  Report    → {REPORT_DIR}/model_comparison_improved.csv")
    print("\nNext: python ml_training/6_compare_results.py")


if __name__ == "__main__":
    train()
