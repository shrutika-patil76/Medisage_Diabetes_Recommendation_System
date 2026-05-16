"""
Step 4: IEEE Research-Grade Plots
Diabetes 130-US Hospitals — RF vs SVM vs XGBoost Medication Recommendation

Figures saved to results/paper_plots/:
  fig1_medication_distribution.png   - prescription rates bar chart
  fig2_missing_values_heatmap.png    - missing data before preprocessing
  fig3_feature_correlation.png       - correlation heatmap after preprocessing
  fig4_before_after_preprocessing.png- distribution shift (age, glucose, A1C, weight)
  fig5_model_comparison_bar.png      - grouped bar: Acc/Prec/Rec/F1/AUC per model
  fig6_auc_heatmap.png               - AUC heatmap (medications x models)
  fig7_f1_heatmap.png                - F1 heatmap
  fig8_radar_chart.png               - radar/spider chart
  fig9_confusion_matrices.png        - 3 confusion matrices side-by-side
  fig10_roc_curves.png               - ROC curves (3 models, top medication)
  fig11_pr_curves.png                - Precision-Recall curves
  fig12_feature_importance.png       - RF feature importance (top 15)
  fig13_cv_boxplots.png              - 5-fold CV AUC box plots
  fig14_threshold_sensitivity.png    - F1 vs threshold curves
"""

import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ── IEEE style ────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif"],
    "font.size":          9,
    "axes.titlesize":     10,
    "axes.labelsize":     9,
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
    "legend.fontsize":    8,
    "figure.dpi":         300,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.3,
    "grid.linestyle":     "--",
})

COL1 = 3.5   # single column (inches)
COL2 = 7.16  # double column

COLORS = {"RandomForest": "#2166ac", "SVM": "#d6604d", "XGBoost": "#1a9641"}
MODELS = ["RandomForest", "SVM", "XGBoost"]
METRICS      = ["accuracy", "precision", "recall", "f1", "test_auc"]
METRIC_LABELS= ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]

OUT_DIR   = "results/diabetes_130us/plots"
RAW_CSV   = "data/diabetes_130us/diabetic_data.csv"
FEAT_CSV  = "data/diabetes_130us/preprocessed/features.csv"
MED_CSV   = "data/diabetes_130us/preprocessed/medication_targets.csv"
ART_DIR   = "results/diabetes_130us/artifacts"
REP_CSV   = "results/diabetes_130us/reports/model_comparison_improved.csv"
MODEL_DIR = "results/diabetes_130us/models_improved"

os.makedirs(OUT_DIR, exist_ok=True)


def save(fig, name, tight=True):
    path = os.path.join(OUT_DIR, name)
    if tight:
        fig.savefig(path, bbox_inches="tight")
    else:
        fig.savefig(path)
    plt.close(fig)
    print(f"  saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 1 — Medication Prescription Rates
# ═══════════════════════════════════════════════════════════════════════════════
def fig1_medication_distribution():
    print("Fig 1: Medication distribution...")
    df = pd.read_csv(RAW_CSV, low_memory=False)
    df.replace("?", None, inplace=True)

    meds = [
        "metformin","repaglinide","nateglinide","chlorpropamide","glimepiride",
        "glipizide","glyburide","pioglitazone","rosiglitazone","acarbose",
        "miglitol","insulin","glyburide-metformin","glipizide-metformin",
        "glimepiride-pioglitazone","metformin-rosiglitazone","metformin-pioglitazone",
    ]
    existing = [m for m in meds if m in df.columns]
    rates = {}
    for m in existing:
        rates[m] = (df[m].isin(["Steady","Up","Down"])).mean() * 100

    rates = {k: v for k, v in sorted(rates.items(), key=lambda x: x[1], reverse=True) if v >= 0.5}

    fig, ax = plt.subplots(figsize=(COL2, 3.2))
    bars = ax.bar(range(len(rates)), list(rates.values()),
                  color="#2166ac", edgecolor="white", linewidth=0.5, alpha=0.85)
    ax.set_xticks(range(len(rates)))
    ax.set_xticklabels(list(rates.keys()), rotation=40, ha="right", fontsize=7.5)
    ax.set_ylabel("Prescription Rate (%)")
    ax.set_title("Fig. 1. Medication Prescription Rates in Diabetes 130-US Dataset (N=101,766)", pad=8)
    for bar, val in zip(bars, rates.values()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=6.5)
    ax.set_ylim(0, max(rates.values()) * 1.18)
    fig.tight_layout()
    save(fig, "fig1_medication_distribution.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 2 — Missing Values Heatmap (before preprocessing)
# ═══════════════════════════════════════════════════════════════════════════════
def fig2_missing_heatmap():
    print("Fig 2: Missing values heatmap...")
    df = pd.read_csv(RAW_CSV, low_memory=False)
    df.replace("?", None, inplace=True)

    # Select columns with any missing
    miss_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    miss_pct = miss_pct[miss_pct > 0].head(20)

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.5))

    # Left: bar chart of missing %
    ax = axes[0]
    ax.barh(miss_pct.index[::-1], miss_pct.values[::-1],
            color="#d6604d", edgecolor="white", linewidth=0.4, alpha=0.85)
    ax.set_xlabel("Missing Values (%)")
    ax.set_title("(a) Missing Value Percentage")
    for i, v in enumerate(miss_pct.values[::-1]):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=6.5)
    ax.set_xlim(0, miss_pct.max() * 1.2)

    # Right: sample heatmap (first 500 rows, top missing cols)
    ax2 = axes[1]
    sample = df[miss_pct.index].head(500).isnull().astype(int)
    sns.heatmap(sample.T, ax=ax2, cmap="Reds", cbar=False,
                xticklabels=False, yticklabels=True, linewidths=0)
    ax2.set_xlabel("Patient Records (sample)")
    ax2.set_title("(b) Missing Pattern (500 samples)")
    ax2.tick_params(axis="y", labelsize=6.5)

    fig.suptitle("Fig. 2. Missing Data Analysis Before Preprocessing", y=1.01, fontsize=10)
    fig.tight_layout()
    save(fig, "fig2_missing_values_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 3 — Feature Correlation Heatmap (after preprocessing)
# ═══════════════════════════════════════════════════════════════════════════════
def fig3_correlation_heatmap():
    print("Fig 3: Feature correlation heatmap...")
    X = pd.read_csv(FEAT_CSV)

    # Pick interpretable subset for readability
    key_cols = [
        "age_numeric","weight_numeric","A1C_numeric","glucose_numeric",
        "time_in_hospital","num_lab_procedures","num_procedures",
        "num_medications","number_outpatient","number_emergency",
        "number_inpatient","number_diagnoses","change_flag","diabetesMed_flag",
        "A1C_x_glucose","bmi_x_age","meds_x_stay","lab_per_day","inpatient_ratio",
    ]
    cols = [c for c in key_cols if c in X.columns]
    corr = X[cols].corr()

    labels = [c.replace("_numeric","").replace("_"," ").title() for c in cols]

    fig, ax = plt.subplots(figsize=(COL2, COL2 * 0.85))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, ax=ax,
                cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 5.5},
                linewidths=0.3, linecolor="white",
                xticklabels=labels, yticklabels=labels,
                cbar_kws={"shrink": 0.7, "label": "Pearson r"})
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=6.5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=6.5)
    ax.set_title("Fig. 3. Feature Correlation Matrix After Preprocessing", pad=8)
    fig.tight_layout()
    save(fig, "fig3_feature_correlation.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 4 — Before vs After Preprocessing distributions
# ═══════════════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════════════
def fig4_before_after():
    print("Fig 4: Before/after preprocessing distributions...")
    raw = pd.read_csv(RAW_CSV, low_memory=False)
    raw.replace("?", None, inplace=True)
    post = pd.read_csv(FEAT_CSV)

    fig, axes = plt.subplots(2, 4, figsize=(COL2, 4.5))

    def age_mid(v):
        try:
            s = str(v).strip().strip("[]()")
            lo, hi = s.split("-"); return (float(lo)+float(hi))/2
        except: return None

    panels = [
        ("age",    raw["age"].apply(age_mid).dropna(),    post["age_numeric"],    "Age (years)"),
        ("weight", raw["weight"].apply(age_mid).dropna(), post["weight_numeric"], "Weight (kg)"),
        ("A1C",    raw["A1Cresult"].map({">8":9,">7":7.5,"Norm":5.5}).dropna(),
                   post["A1C_numeric"], "HbA1c (%)"),
        ("glucose",raw["max_glu_serum"].map({">300":350,">200":250,"Norm":100}).dropna(),
                   post["glucose_numeric"], "Glucose (mg/dL)"),
    ]

    for col, (key, before, after, xlabel) in enumerate(panels):
        for row, (data, title, color) in enumerate([
            (before, "Before", "#d6604d"),
            (after,  "After",  "#2166ac"),
        ]):
            ax = axes[row][col]
            ax.hist(data.dropna(), bins=30, color=color, alpha=0.8,
                    edgecolor="white", linewidth=0.3, density=True)
            ax.set_xlabel(xlabel, fontsize=7.5)
            ax.set_ylabel("Density" if col == 0 else "", fontsize=7.5)
            if row == 0:
                ax.set_title(f"({chr(97+col)}) {xlabel.split()[0]}", fontsize=8.5)
            mean_val = data.dropna().mean()
            ax.axvline(mean_val, color="black", linestyle="--", linewidth=0.8, alpha=0.7)
            ax.text(0.97, 0.93, f"μ={mean_val:.1f}", transform=ax.transAxes,
                    ha="right", fontsize=6.5, color="black")
            if col == 0:
                ax.set_ylabel(f"{'Before' if row==0 else 'After'}\nDensity", fontsize=7.5)

    fig.suptitle("Fig. 4. Feature Distributions Before and After Preprocessing", fontsize=10, y=1.01)
    fig.tight_layout()
    save(fig, "fig4_before_after_preprocessing.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 5 — Grouped bar chart: model comparison across metrics
# ═══════════════════════════════════════════════════════════════════════════════
def fig5_model_comparison_bar():
    print("Fig 5: Model comparison bar chart...")
    df = pd.read_csv(REP_CSV)
    avg = df.groupby("model")[METRICS].mean().reindex(MODELS)

    x = np.arange(len(METRICS))
    w = 0.25
    fig, ax = plt.subplots(figsize=(COL2, 3.2))

    for i, model in enumerate(MODELS):
        vals = avg.loc[model, METRICS].values
        bars = ax.bar(x + i*w, vals, w, label=model,
                      color=COLORS[model], edgecolor="white", linewidth=0.4, alpha=0.88)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=5.8, rotation=90)

    ax.set_xticks(x + w)
    ax.set_xticklabels(METRIC_LABELS)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.18)
    ax.set_title("Fig. 5. Average Performance Comparison: RF vs SVM vs XGBoost", pad=8)
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    save(fig, "fig5_model_comparison_bar.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 6 — AUC Heatmap (medications × models)
# ═══════════════════════════════════════════════════════════════════════════════
def fig6_auc_heatmap():
    print("Fig 6: AUC heatmap...")
    df = pd.read_csv(REP_CSV)
    pivot = df.pivot(index="medication", columns="model", values="test_auc")[MODELS]
    pivot = pivot.sort_values("XGBoost", ascending=False)

    fig, ax = plt.subplots(figsize=(COL1 + 0.5, len(pivot)*0.38 + 1.0))
    sns.heatmap(pivot, ax=ax, annot=True, fmt=".3f", annot_kws={"size": 7.5},
                cmap="YlOrRd", vmin=0.5, vmax=1.0, linewidths=0.4, linecolor="white",
                cbar_kws={"label": "AUC-ROC", "shrink": 0.8})
    ax.set_xlabel("Model")
    ax.set_ylabel("Medication")
    ax.set_title("Fig. 6. AUC-ROC Heatmap\n(Medications × Models)", pad=8)
    ax.set_xticklabels(MODELS, rotation=0)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig6_auc_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 7 — F1 Heatmap
# ═══════════════════════════════════════════════════════════════════════════════
def fig7_f1_heatmap():
    print("Fig 7: F1 heatmap...")
    df = pd.read_csv(REP_CSV)
    pivot = df.pivot(index="medication", columns="model", values="f1")[MODELS]
    pivot = pivot.sort_values("XGBoost", ascending=False)

    fig, ax = plt.subplots(figsize=(COL1 + 0.5, len(pivot)*0.38 + 1.0))
    sns.heatmap(pivot, ax=ax, annot=True, fmt=".3f", annot_kws={"size": 7.5},
                cmap="Blues", vmin=0.0, vmax=1.0, linewidths=0.4, linecolor="white",
                cbar_kws={"label": "F1-Score", "shrink": 0.8})
    ax.set_xlabel("Model")
    ax.set_ylabel("Medication")
    ax.set_title("Fig. 7. F1-Score Heatmap\n(Medications × Models)", pad=8)
    ax.set_xticklabels(MODELS, rotation=0)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig7_f1_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 8 — Radar / Spider Chart
# ═══════════════════════════════════════════════════════════════════════════════
def fig8_radar():
    print("Fig 8: Radar chart...")
    df = pd.read_csv(REP_CSV)
    avg = df.groupby("model")[METRICS].mean().reindex(MODELS)

    cats = METRIC_LABELS
    N = len(cats)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(COL1, COL1), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"], fontsize=6)
    ax.grid(color="grey", linestyle="--", linewidth=0.5, alpha=0.5)

    for model in MODELS:
        vals = avg.loc[model, METRICS].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=1.5, linestyle="solid",
                label=model, color=COLORS[model])
        ax.fill(angles, vals, alpha=0.12, color=COLORS[model])

    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), framealpha=0.9)
    ax.set_title("Fig. 8. Radar Chart:\nModel Performance Comparison", pad=18, fontsize=10)
    fig.tight_layout()
    save(fig, "fig8_radar_chart.png")



# ═══════════════════════════════════════════════════════════════════════════════
# FIG 9 — Confusion Matrices (3 models, top medication)
# ═══════════════════════════════════════════════════════════════════════════════
def fig9_confusion_matrices():
    print("Fig 9: Confusion matrices...")
    X = pd.read_csv(FEAT_CSV)
    Y = pd.read_csv(MED_CSV)
    meds = Y.columns.tolist()
    best_med = meds[0]

    _, X_test, _, Y_test = train_test_split(
        X, Y, test_size=0.20, random_state=42, stratify=Y[best_med])
    y_test = Y_test[best_med].values

    thr_data = {}
    if os.path.exists(f"{ART_DIR}/thresholds.json"):
        thr_data = json.load(open(f"{ART_DIR}/thresholds.json"))

    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.8))
    for idx, (ax, model_name) in enumerate(zip(axes, MODELS)):
        path = f"{MODEL_DIR}/{best_med}__{model_name}.pkl"
        if not os.path.exists(path):
            ax.set_visible(False)
            continue
        clf    = joblib.load(path)
        thr    = thr_data.get(f"{best_med}__{model_name}", 0.5)
        y_prob = clf.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= thr).astype(int)
        cm     = confusion_matrix(y_test, y_pred)

        sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                    cmap="Blues", linewidths=0.5, linecolor="white",
                    xticklabels=["Not Rx", "Rx"],
                    yticklabels=["Not Rx", "Rx"],
                    annot_kws={"size": 9}, cbar=False)
        acc = accuracy_score(y_test, y_pred)
        f1v = f1_score(y_test, y_pred, zero_division=0)
        letter = chr(97 + idx)
        ax.set_title(f"({letter}) {model_name}\nAcc={acc:.3f}  F1={f1v:.3f}", fontsize=8.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle(f"Fig. 9. Confusion Matrices — {best_med.title()} (Test Set)",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "fig9_confusion_matrices.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 10 — ROC Curves (3 models, top medication)
# ═══════════════════════════════════════════════════════════════════════════════
def fig10_roc_curves():
    print("Fig 10: ROC curves...")
    X = pd.read_csv(FEAT_CSV)
    Y = pd.read_csv(MED_CSV)
    meds = Y.columns.tolist()
    best_med = meds[0]

    _, X_test, _, Y_test = train_test_split(
        X, Y, test_size=0.20, random_state=42, stratify=Y[best_med])
    y_test = Y_test[best_med].values

    fig, ax = plt.subplots(figsize=(COL1, COL1 * 0.85))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5, label="Random (AUC=0.500)")

    for model_name in MODELS:
        path = f"{MODEL_DIR}/{best_med}__{model_name}.pkl"
        if not os.path.exists(path):
            continue
        clf    = joblib.load(path)
        y_prob = clf.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=1.8, color=COLORS[model_name],
                label=f"{model_name} (AUC={roc_auc:.3f})")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"Fig. 10. ROC Curves\n({best_med.title()})", pad=8)
    ax.legend(loc="lower right", framealpha=0.9)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    fig.tight_layout()
    save(fig, "fig10_roc_curves.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 11 — Precision-Recall Curves
# ═══════════════════════════════════════════════════════════════════════════════
def fig11_pr_curves():
    print("Fig 11: Precision-Recall curves...")
    X = pd.read_csv(FEAT_CSV)
    Y = pd.read_csv(MED_CSV)
    meds = Y.columns.tolist()
    best_med = meds[0]

    _, X_test, _, Y_test = train_test_split(
        X, Y, test_size=0.20, random_state=42, stratify=Y[best_med])
    y_test = Y_test[best_med].values
    baseline = y_test.mean()

    fig, ax = plt.subplots(figsize=(COL1, COL1 * 0.85))
    ax.axhline(baseline, color="k", linestyle="--", linewidth=0.8,
               alpha=0.5, label=f"Baseline (AP={baseline:.3f})")

    for model_name in MODELS:
        path = f"{MODEL_DIR}/{best_med}__{model_name}.pkl"
        if not os.path.exists(path):
            continue
        clf    = joblib.load(path)
        y_prob = clf.predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        ax.plot(rec, prec, linewidth=1.8, color=COLORS[model_name],
                label=f"{model_name} (AP={ap:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Fig. 11. Precision-Recall Curves\n({best_med.title()})", pad=8)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    fig.tight_layout()
    save(fig, "fig11_pr_curves.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 12 — Feature Importance (Random Forest, top 15)
# ═══════════════════════════════════════════════════════════════════════════════
def fig12_feature_importance():
    print("Fig 12: Feature importance...")
    X = pd.read_csv(FEAT_CSV)
    Y = pd.read_csv(MED_CSV)
    meds = Y.columns.tolist()
    best_med = meds[0]

    X_train, _, Y_train, _ = train_test_split(
        X, Y, test_size=0.20, random_state=42, stratify=Y[best_med])

    path = f"{MODEL_DIR}/{best_med}__RandomForest.pkl"
    if not os.path.exists(path):
        print("  RF model not found, skipping.")
        return

    clf = joblib.load(path)

    # RF is a plain RandomForestClassifier (not wrapped in CalibratedClassifierCV)
    # Walk the object tree to find feature_importances_
    def extract_rf(obj):
        if hasattr(obj, "feature_importances_"):
            return obj
        for attr in ["estimator", "base_estimator"]:
            if hasattr(obj, attr):
                r = extract_rf(getattr(obj, attr))
                if r is not None:
                    return r
        if hasattr(obj, "calibrated_classifiers_"):
            for cc in obj.calibrated_classifiers_:
                r = extract_rf(cc)
                if r is not None:
                    return r
        if hasattr(obj, "estimators_"):
            for est in obj.estimators_:
                r = extract_rf(est)
                if r is not None:
                    return r
        return None

    base = extract_rf(clf)
    if base is None:
        # Retrain a small RF just for importance (fast, n_estimators=50)
        print("  Retraining small RF for feature importance...")
        from sklearn.ensemble import RandomForestClassifier as RFC
        base = RFC(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
        base.fit(X_train, Y_train[best_med].values)

    importances = base.feature_importances_
    feat_names  = X.columns.tolist()
    top_n = 15
    idx = np.argsort(importances)[::-1][:top_n]
    top_imp   = importances[idx]
    top_names = [feat_names[i].replace("_numeric","").replace("_"," ").title() for i in idx]

    fig, ax = plt.subplots(figsize=(COL1 + 0.3, 3.8))
    colors_bar = plt.cm.Blues(np.linspace(0.4, 0.9, top_n))[::-1]
    bars = ax.barh(range(top_n), top_imp[::-1], color=colors_bar[::-1],
                   edgecolor="white", linewidth=0.3)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_names[::-1], fontsize=7.5)
    ax.set_xlabel("Feature Importance (Gini)")
    ax.set_title(f"Fig. 12. Top-{top_n} Feature Importances\n(Random Forest — {best_med.title()})", pad=8)
    for bar, val in zip(bars, top_imp[::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=6.5)
    ax.set_xlim(0, top_imp.max() * 1.2)
    fig.tight_layout()
    save(fig, "fig12_feature_importance.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 13 — Cross-Validation AUC Box Plots
# ═══════════════════════════════════════════════════════════════════════════════
def fig13_cv_boxplots():
    print("Fig 13: CV box plots (this may take a few minutes)...")
    df_rep = pd.read_csv(REP_CSV)
    meds   = df_rep["medication"].unique().tolist()

    # Use cv_auc column from the report (already computed during training)
    fig, ax = plt.subplots(figsize=(COL2, 3.0))

    data_by_model = {}
    for model_name in MODELS:
        sub = df_rep[df_rep["model"] == model_name]
        data_by_model[model_name] = sub["cv_auc"].values

    positions = [1, 2, 3]
    bp = ax.boxplot(
        [data_by_model[m] for m in MODELS],
        positions=positions,
        widths=0.5,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(linewidth=1.0),
        capprops=dict(linewidth=1.0),
        flierprops=dict(marker="o", markersize=3, alpha=0.5),
    )
    for patch, model_name in zip(bp["boxes"], MODELS):
        patch.set_facecolor(COLORS[model_name])
        patch.set_alpha(0.75)

    # Overlay individual points
    for pos, model_name in zip(positions, MODELS):
        vals = data_by_model[model_name]
        jitter = np.random.RandomState(42).uniform(-0.12, 0.12, len(vals))
        ax.scatter(pos + jitter, vals, color=COLORS[model_name],
                   alpha=0.5, s=12, zorder=3)

    ax.set_xticks(positions)
    ax.set_xticklabels(MODELS)
    ax.set_ylabel("5-Fold CV AUC-ROC")
    ax.set_title("Fig. 13. Cross-Validation AUC Distribution per Model\n(All Medications)", pad=8)

    # Annotate medians
    for pos, model_name in zip(positions, MODELS):
        med_val = np.median(data_by_model[model_name])
        ax.text(pos, med_val + 0.005, f"{med_val:.3f}",
                ha="center", va="bottom", fontsize=7, fontweight="bold")

    fig.tight_layout()
    save(fig, "fig13_cv_boxplots.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 14 — Threshold Sensitivity (F1 vs threshold, top medication)
# ═══════════════════════════════════════════════════════════════════════════════
def fig14_threshold_sensitivity():
    print("Fig 14: Threshold sensitivity...")
    X = pd.read_csv(FEAT_CSV)
    Y = pd.read_csv(MED_CSV)
    meds = Y.columns.tolist()
    best_med = meds[0]

    _, X_test, _, Y_test = train_test_split(
        X, Y, test_size=0.20, random_state=42, stratify=Y[best_med])
    y_test = Y_test[best_med].values

    thresholds = np.arange(0.10, 0.91, 0.02)
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.8))

    # Left: F1 vs threshold
    ax = axes[0]
    for model_name in MODELS:
        path = f"{MODEL_DIR}/{best_med}__{model_name}.pkl"
        if not os.path.exists(path):
            continue
        clf    = joblib.load(path)
        y_prob = clf.predict_proba(X_test)[:, 1]
        f1s = [f1_score(y_test, (y_prob >= t).astype(int), zero_division=0)
               for t in thresholds]
        ax.plot(thresholds, f1s, linewidth=1.8, color=COLORS[model_name], label=model_name)
        best_t = thresholds[np.argmax(f1s)]
        ax.axvline(best_t, color=COLORS[model_name], linestyle=":", linewidth=0.8, alpha=0.7)

    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("F1-Score")
    ax.set_title(f"(a) F1 vs Threshold\n({best_med.title()})", fontsize=8.5)
    ax.legend(fontsize=7, framealpha=0.9)
    ax.set_xlim([0.1, 0.9])

    # Right: Precision & Recall vs threshold (XGBoost only)
    ax2 = axes[1]
    path = f"{MODEL_DIR}/{best_med}__XGBoost.pkl"
    if os.path.exists(path):
        clf    = joblib.load(path)
        y_prob = clf.predict_proba(X_test)[:, 1]
        precs = [precision_score(y_test, (y_prob >= t).astype(int), zero_division=0)
                 for t in thresholds]
        recs  = [recall_score(y_test, (y_prob >= t).astype(int), zero_division=0)
                 for t in thresholds]
        f1s   = [f1_score(y_test, (y_prob >= t).astype(int), zero_division=0)
                 for t in thresholds]
        ax2.plot(thresholds, precs, linewidth=1.8, color="#2166ac", label="Precision")
        ax2.plot(thresholds, recs,  linewidth=1.8, color="#d6604d", label="Recall")
        ax2.plot(thresholds, f1s,   linewidth=1.8, color="#1a9641", label="F1-Score", linestyle="--")
        best_t = thresholds[np.argmax(f1s)]
        ax2.axvline(best_t, color="black", linestyle=":", linewidth=1.0,
                    label=f"Best thr={best_t:.2f}")

    ax2.set_xlabel("Decision Threshold")
    ax2.set_ylabel("Score")
    ax2.set_title(f"(b) Prec/Rec/F1 vs Threshold\n(XGBoost — {best_med.title()})", fontsize=8.5)
    ax2.legend(fontsize=7, framealpha=0.9)
    ax2.set_xlim([0.1, 0.9])

    fig.suptitle("Fig. 14. Threshold Sensitivity Analysis", fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "fig14_threshold_sensitivity.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 15 — Overall metric summary table (as figure)
# ═══════════════════════════════════════════════════════════════════════════════
def fig15_summary_table():
    print("Fig 15: Summary table...")
    df = pd.read_csv(REP_CSV)
    avg = df.groupby("model")[METRICS].mean().reindex(MODELS).round(4)
    avg.columns = METRIC_LABELS
    avg.index.name = "Model"

    fig, ax = plt.subplots(figsize=(COL2, 1.6))
    ax.axis("off")
    tbl = ax.table(
        cellText=avg.values,
        rowLabels=avg.index,
        colLabels=avg.columns,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 1.6)

    # Header style
    for (r, c), cell in tbl.get_celld().items():
        if r == 0 or c == -1:
            cell.set_facecolor("#2166ac")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f0f4f8")
        cell.set_edgecolor("white")

    # Highlight best value per column
    for col_idx, metric in enumerate(METRICS):
        best_row = avg[METRIC_LABELS[col_idx]].idxmax()
        best_r   = MODELS.index(best_row) + 1
        tbl[(best_r, col_idx)].set_facecolor("#d4edda")
        tbl[(best_r, col_idx)].set_text_props(fontweight="bold")

    ax.set_title("Fig. 15. Average Performance Summary (All Medications)",
                 pad=12, fontsize=10)
    fig.tight_layout()
    save(fig, "fig15_summary_table.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIG 16 — Per-medication best model bar chart
# ═══════════════════════════════════════════════════════════════════════════════
def fig16_best_model_per_med():
    print("Fig 16: Best model per medication...")
    df = pd.read_csv(REP_CSV)
    best_rows = df.loc[df.groupby("medication")["test_auc"].idxmax()]
    best_rows = best_rows.sort_values("test_auc", ascending=True)

    fig, ax = plt.subplots(figsize=(COL2, len(best_rows) * 0.38 + 1.2))
    bar_colors = [COLORS[m] for m in best_rows["model"]]
    bars = ax.barh(range(len(best_rows)), best_rows["test_auc"].values,
                   color=bar_colors, edgecolor="white", linewidth=0.4, alpha=0.88)
    ax.set_yticks(range(len(best_rows)))
    ax.set_yticklabels(best_rows["medication"].values, fontsize=7.5)
    ax.set_xlabel("Best AUC-ROC")
    ax.set_title("Fig. 16. Best Model AUC per Medication", pad=8)
    ax.set_xlim(0.4, 1.05)

    for bar, (_, row) in zip(bars, best_rows.iterrows()):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f"{row['test_auc']:.3f} ({row['model'][:2]})",
                va="center", fontsize=6.5)

    # Legend
    patches = [mpatches.Patch(color=COLORS[m], label=m) for m in MODELS]
    ax.legend(handles=patches, loc="lower right", fontsize=7, framealpha=0.9)
    fig.tight_layout()
    save(fig, "fig16_best_model_per_medication.png")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def check_prerequisites():
    missing = []
    for f in [RAW_CSV, FEAT_CSV, MED_CSV, REP_CSV]:
        if not os.path.exists(f):
            missing.append(f)
    if missing:
        print("ERROR: Missing required files:")
        for f in missing:
            print(f"  {f}")
        print("\nRun in order:")
        print("  python ml_training/1_download_dataset.py")
        print("  python ml_training/2_preprocess.py")
        print("  python ml_training/3_train_models.py")
        return False
    return True


def main():
    print("=" * 65)
    print("IEEE Research Plots — Diabetes 130-US Medication Recommendation")
    print("=" * 65)
    print(f"Output directory: {OUT_DIR}\n")

    if not check_prerequisites():
        return

    fig1_medication_distribution()
    fig2_missing_heatmap()
    fig3_correlation_heatmap()
    fig4_before_after()
    fig5_model_comparison_bar()
    fig6_auc_heatmap()
    fig7_f1_heatmap()
    fig8_radar()
    fig9_confusion_matrices()
    fig10_roc_curves()
    fig11_pr_curves()
    fig12_feature_importance()
    fig13_cv_boxplots()
    fig14_threshold_sensitivity()
    fig15_summary_table()
    fig16_best_model_per_med()

    print("\n" + "=" * 65)
    print(f"All 16 figures saved to: {OUT_DIR}/")
    print("=" * 65)
    files = sorted(os.listdir(OUT_DIR))
    for f in files:
        size = os.path.getsize(os.path.join(OUT_DIR, f)) // 1024
        print(f"  {f}  ({size} KB)")


if __name__ == "__main__":
    main()
