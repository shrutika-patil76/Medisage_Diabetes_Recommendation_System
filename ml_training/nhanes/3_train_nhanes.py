"""
NHANES Pipeline Step 3: Train RF, SVM, XGBoost on NHANES dataset
Same architecture as 130-US pipeline with SMOTE for imbalance.
Saves to results/nhanes_models/ and results/nhanes_reports/
"""
import os, json, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
warnings.filterwarnings("ignore")

FEAT_CSV  = "data/nhanes/preprocessed/features.csv"
MED_CSV   = "data/nhanes/preprocessed/targets.csv"
ART_DIR   = "results/nhanes_artifacts"
MODEL_DIR = "results/nhanes_models"
REP_DIR   = "results/nhanes_reports"
RANDOM_STATE = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REP_DIR,   exist_ok=True)


def build_models(neg_pos):
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=None, max_features="sqrt",
        min_samples_leaf=2, class_weight="balanced_subsample",
        random_state=RANDOM_STATE, n_jobs=-1)

    svm = CalibratedClassifierCV(
        SGDClassifier(loss="modified_huber", penalty="elasticnet",
                      alpha=5e-5, l1_ratio=0.15, max_iter=2000,
                      class_weight="balanced", random_state=RANDOM_STATE),
        cv=3, method="isotonic")

    xgb = XGBClassifier(
        n_estimators=400, max_depth=7, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, min_child_weight=3,
        scale_pos_weight=neg_pos, eval_metric="aucpr",
        random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)

    return {"RandomForest": rf, "SVM": svm, "XGBoost": xgb}


def apply_smote(X_tr, y_tr):
    pos = y_tr.mean()
    if pos <= 0 or pos >= 1:
        return X_tr, y_tr
    ratio = (1-pos)/pos
    if ratio <= 3:
        return X_tr, y_tr
    strategy = 0.40 if ratio <= 15 else 0.30
    try:
        k = min(5, int(y_tr.sum())-1)
        if k < 1:
            return X_tr, y_tr
        res = SMOTETomek(smote=SMOTE(sampling_strategy=strategy,
                                      k_neighbors=k,
                                      random_state=RANDOM_STATE),
                         random_state=RANDOM_STATE)
        return res.fit_resample(X_tr, y_tr)
    except Exception:
        try:
            k = min(5, int(y_tr.sum())-1)
            if k < 1:
                return X_tr, y_tr
            return SMOTE(sampling_strategy=strategy, k_neighbors=k,
                         random_state=RANDOM_STATE).fit_resample(X_tr, y_tr)
        except Exception:
            return X_tr, y_tr


def best_threshold(clf, X_val, y_val):
    proba = clf.predict_proba(X_val)[:, 1]
    best_f1, best_t = 0.0, 0.5
    for t in np.arange(0.15, 0.85, 0.025):
        f = f1_score(y_val, (proba >= t).astype(int), zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, t
    return round(best_t, 3)


def train():
    print("="*60)
    print("NHANES Training: RF | SVM | XGBoost")
    print("="*60)

    if not os.path.exists(FEAT_CSV):
        print(f"ERROR: {FEAT_CSV} not found")
        print("Run: python ml_training/nhanes/2_preprocess_nhanes.py")
        return

    X = pd.read_csv(FEAT_CSV)
    Y = pd.read_csv(MED_CSV)
    medications = Y.columns.tolist()

    print(f"\n  Features : {X.shape}")
    print(f"  Targets  : {Y.shape}  ({len(medications)} medications)")

    if len(X) < 100:
        print(f"ERROR: Only {len(X)} patients — too few to train. Check preprocessing.")
        return

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.20, random_state=RANDOM_STATE,
        stratify=Y[medications[0]])
    X_tr, X_val, Y_tr, Y_val = train_test_split(
        X_train, Y_train, test_size=0.10, random_state=RANDOM_STATE)

    print(f"  Train: {len(X_tr):,}  Val: {len(X_val):,}  Test: {len(X_test):,}\n")

    all_results, best_names, thresholds = [], {}, {}

    for med in medications:
        y_tr   = Y_tr[med].values
        y_val  = Y_val[med].values
        y_test = Y_test[med].values

        pos = y_tr.mean()
        neg_pos = max(1.0, (1-pos)/pos) if pos > 0 else 1.0

        X_res, y_res = apply_smote(X_tr, y_tr)
        print(f"── {med}  (pos={pos*100:.1f}%  train={len(X_res):,}) ──")

        med_results = {}
        models = build_models(neg_pos)

        for name, clf in models.items():
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            try:
                cv_auc = cross_val_score(clf, X_res, y_res, cv=cv,
                                         scoring="roc_auc", n_jobs=-1).mean()
            except Exception:
                cv_auc = 0.5

            clf.fit(X_res, y_res)
            t = best_threshold(clf, X_val, y_val)
            thresholds[f"{med}__{name}"] = t

            y_prob = clf.predict_proba(X_test)[:, 1]
            y_pred = (y_prob >= t).astype(int)

            acc  = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec  = recall_score(y_test, y_pred, zero_division=0)
            f1   = f1_score(y_test, y_pred, zero_division=0)
            try:    auc = roc_auc_score(y_test, y_prob)
            except: auc = 0.5

            med_results[name] = dict(cv_auc=round(cv_auc,4), test_auc=round(auc,4),
                accuracy=round(acc,4), precision=round(prec,4),
                recall=round(rec,4), f1=round(f1,4), threshold=t)

            print(f"  {name:<14} CV-AUC={cv_auc:.3f}  AUC={auc:.3f}  "
                  f"F1={f1:.3f}  Acc={acc:.3f}")

            all_results.append({"medication": med, "model": name, **med_results[name]})
            joblib.dump(clf, f"{MODEL_DIR}/{med}__{name}.pkl")

        best = max(med_results, key=lambda n: med_results[n]["test_auc"])
        best_names[med] = best
        print(f"  Best: {best}  (AUC={med_results[best]['test_auc']:.3f})\n")

    df = pd.DataFrame(all_results)
    df.to_csv(f"{REP_DIR}/model_comparison.csv", index=False)

    with open(f"{ART_DIR}/best_models.json","w") as f:
        json.dump(best_names, f, indent=2)
    with open(f"{ART_DIR}/thresholds.json","w") as f:
        json.dump(thresholds, f, indent=2)

    print("="*60)
    print("NHANES RESULTS SUMMARY")
    print("="*60)
    print(f"\n  {'Medication':<22} {'Best':<14} {'AUC':>6}  {'F1':>6}  {'Recall':>7}  {'Acc':>7}")
    print("  "+"-"*62)
    for med, name in best_names.items():
        r = df[(df.medication==med)&(df.model==name)].iloc[0]
        print(f"  {med:<22} {name:<14} {r.test_auc:>6.3f}  {r.f1:>6.3f}  {r.recall:>7.3f}  {r.accuracy:>7.3f}")

    print("\n  Averages by model:")
    for name in ["RandomForest","SVM","XGBoost"]:
        s = df[df.model==name]
        print(f"  {name:<14}  AUC={s.test_auc.mean():.3f}  F1={s.f1.mean():.3f}  "
              f"Recall={s.recall.mean():.3f}  Acc={s.accuracy.mean():.3f}")

    print(f"\n  Models  -> {MODEL_DIR}/")
    print(f"  Report  -> {REP_DIR}/model_comparison.csv")


if __name__ == "__main__":
    train()
