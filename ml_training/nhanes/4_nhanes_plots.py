"""
NHANES Research Plots - IEEE format
Generates figures for NHANES 2013-2018 dataset analysis
Saved to results/nhanes_plots/
"""
import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    accuracy_score, f1_score, roc_auc_score)
warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
    "font.size":9,"axes.titlesize":10,"axes.labelsize":9,
    "xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,
    "figure.dpi":300,"savefig.dpi":300,"savefig.bbox":"tight",
    "axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.alpha":0.3,"grid.linestyle":"--",
})

COL1=3.5; COL2=7.16
COLORS={"RandomForest":"#2166ac","SVM":"#d6604d","XGBoost":"#1a9641"}
MODELS=["RandomForest","SVM","XGBoost"]
METRICS=["accuracy","precision","recall","f1","test_auc"]
MLABELS=["Accuracy","Precision","Recall","F1-Score","AUC-ROC"]

FEAT_CSV  = "data/nhanes/preprocessed/features.csv"
MED_CSV   = "data/nhanes/preprocessed/targets.csv"
REP_CSV   = "results/nhanes/reports/model_comparison.csv"
MODEL_DIR = "results/nhanes/models"
ART_DIR   = "results/nhanes/artifacts"
OUT_DIR   = "results/nhanes/plots"
os.makedirs(OUT_DIR, exist_ok=True)

def save(fig, name):
    p = os.path.join(OUT_DIR, name)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("  saved -> " + p)

def n1_target_distribution():
    print("N1: Target distribution...")
    Y = pd.read_csv(MED_CSV)
    meds = Y.columns.tolist()
    rates = {m: Y[m].mean()*100 for m in meds}
    fig, ax = plt.subplots(figsize=(COL1+0.5, 3.0))
    colors = ["#2166ac","#1a9641","#d6604d","#f59e0b"]
    bars = ax.bar(range(len(rates)), list(rates.values()),
                  color=colors, edgecolor="white", linewidth=0.5, alpha=0.85)
    ax.set_xticks(range(len(rates)))
    ax.set_xticklabels([m.replace("_"," ").title() for m in rates.keys()],
                       rotation=20, ha="right", fontsize=7.5)
    ax.set_ylabel("Prescription Rate (%)")
    ax.set_title("Fig. N1. Medication Rates — NHANES 2013-2018\n(N=7,811 diabetic adults)", pad=8)
    for bar, val in zip(bars, rates.values()):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                str(round(val,1))+"%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, max(rates.values())*1.2)
    fig.tight_layout()
    save(fig, "n1_target_distribution.png")

def n2_feature_distributions():
    print("N2: Feature distributions...")
    X = pd.read_csv(FEAT_CSV)
    num_cols = ["age","hba1c","glucose","bmi","bp_systolic","bp_diastolic","total_cholesterol","hdl"]
    existing = [c for c in num_cols if c in X.columns]
    labels   = [c.replace("_"," ").title() for c in existing]
    fig, axes = plt.subplots(2, 4, figsize=(COL2, 4.5))
    axes = axes.flatten()
    for i, (col, label) in enumerate(zip(existing, labels)):
        ax = axes[i]
        data = X[col].dropna()
        ax.hist(data, bins=30, color="#2166ac", edgecolor="white",
                linewidth=0.3, alpha=0.8)
        ax.axvline(data.median(), color="#d6604d", linewidth=1.5,
                   linestyle="--", label="Median")
        ax.set_title(label, fontsize=8.5)
        ax.set_xlabel("Value", fontsize=7.5)
        ax.set_ylabel("Count", fontsize=7.5)
        ax.legend(fontsize=6.5)
    for j in range(len(existing), len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Fig. N2. Feature Distributions — NHANES Diabetic Patients", fontsize=10, y=1.01)
    fig.tight_layout()
    save(fig, "n2_feature_distributions.png")

def n3_correlation_heatmap():
    print("N3: Correlation heatmap...")
    X = pd.read_csv(FEAT_CSV)
    num_cols = [c for c in X.columns if X[c].dtype in [float, int]]
    corr = X[num_cols].corr()
    labels = [c.replace("_numeric","").replace("_"," ").title() for c in num_cols]
    fig, ax = plt.subplots(figsize=(COL2*0.75, COL2*0.65))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, ax=ax, cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size":6.5}, linewidths=0.3, linecolor="white",
                xticklabels=labels, yticklabels=labels,
                cbar_kws={"shrink":0.7,"label":"Pearson r"})
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=6.5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=6.5)
    ax.set_title("Fig. N3. Feature Correlation Matrix — NHANES", pad=8)
    fig.tight_layout()
    save(fig, "n3_correlation_heatmap.png")

def n4_model_comparison_bar():
    print("N4: Model comparison bar...")
    df = pd.read_csv(REP_CSV)
    avg = df.groupby("model")[METRICS].mean().reindex(MODELS)
    x = np.arange(len(MODELS)); w = 0.15
    fig, ax = plt.subplots(figsize=(COL2, 3.2))
    for i, (metric, label) in enumerate(zip(METRICS, MLABELS)):
        offset = (i - len(METRICS)//2) * w
        bars = ax.bar(x + offset, avg[metric], w, label=label,
                      edgecolor="white", linewidth=0.3, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Fig. N4. Model Comparison — NHANES Dataset\n(RF vs SVM vs XGBoost, avg across 4 medications)", pad=8)
    ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5,1.0))
    fig.tight_layout()
    save(fig, "n4_model_comparison_bar.png")

def n5_auc_heatmap():
    print("N5: AUC heatmap...")
    df = pd.read_csv(REP_CSV)
    pivot = df.pivot(index="medication", columns="model", values="test_auc").reindex(columns=MODELS)
    fig, ax = plt.subplots(figsize=(COL1+0.5, 2.8))
    sns.heatmap(pivot, ax=ax, cmap="YlOrRd", annot=True, fmt=".3f",
                annot_kws={"size":9}, linewidths=0.5, linecolor="white",
                vmin=0.5, vmax=1.0, cbar_kws={"shrink":0.8,"label":"AUC-ROC"})
    ax.set_title("Fig. N5. AUC-ROC Heatmap — NHANES", pad=8)
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    save(fig, "n5_auc_heatmap.png")

def n6_f1_heatmap():
    print("N6: F1 heatmap...")
    df = pd.read_csv(REP_CSV)
    pivot = df.pivot(index="medication", columns="model", values="f1").reindex(columns=MODELS)
    fig, ax = plt.subplots(figsize=(COL1+0.5, 2.8))
    sns.heatmap(pivot, ax=ax, cmap="Blues", annot=True, fmt=".3f",
                annot_kws={"size":9}, linewidths=0.5, linecolor="white",
                vmin=0, vmax=1.0, cbar_kws={"shrink":0.8,"label":"F1-Score"})
    ax.set_title("Fig. N6. F1-Score Heatmap — NHANES", pad=8)
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    save(fig, "n6_f1_heatmap.png")

def n7_roc_curves():
    print("N7: ROC curves...")
    X = pd.read_csv(FEAT_CSV); Y = pd.read_csv(MED_CSV)
    meds = Y.columns.tolist(); best_med = meds[0]
    _, X_test, _, Y_test = train_test_split(X, Y, test_size=0.20,
        random_state=42, stratify=Y[best_med])
    y_test = Y_test[best_med].values
    fig, ax = plt.subplots(figsize=(COL1, COL1*0.85))
    ax.plot([0,1],[0,1],"k--",linewidth=0.8,alpha=0.5,label="Random (0.500)")
    for mn in MODELS:
        path = os.path.join(MODEL_DIR, best_med+"__"+mn+".pkl")
        if not os.path.exists(path): continue
        clf = joblib.load(path)
        y_prob = clf.predict_proba(X_test)[:,1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=1.8, color=COLORS[mn],
                label=mn+" (AUC="+str(round(roc_auc,3))+")")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("Fig. N7. ROC Curves — NHANES\n("+best_med.title()+")", pad=8)
    ax.legend(loc="lower right", framealpha=0.9)
    ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
    fig.tight_layout()
    save(fig, "n7_roc_curves.png")

def n8_confusion_matrices():
    print("N8: Confusion matrices...")
    X = pd.read_csv(FEAT_CSV); Y = pd.read_csv(MED_CSV)
    meds = Y.columns.tolist(); best_med = meds[0]
    _, X_test, _, Y_test = train_test_split(X, Y, test_size=0.20,
        random_state=42, stratify=Y[best_med])
    y_test = Y_test[best_med].values
    thr_data = {}
    if os.path.exists(ART_DIR+"/thresholds.json"):
        thr_data = json.load(open(ART_DIR+"/thresholds.json"))
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.8))
    for idx, (ax, mn) in enumerate(zip(axes, MODELS)):
        path = os.path.join(MODEL_DIR, best_med+"__"+mn+".pkl")
        if not os.path.exists(path):
            ax.set_visible(False); continue
        clf = joblib.load(path)
        thr = thr_data.get(best_med+"__"+mn, 0.5)
        y_prob = clf.predict_proba(X_test)[:,1]
        y_pred = (y_prob >= thr).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", ax=ax, cmap="Blues",
                    linewidths=0.5, linecolor="white",
                    xticklabels=["Not Rx","Rx"], yticklabels=["Not Rx","Rx"],
                    annot_kws={"size":9}, cbar=False)
        acc = accuracy_score(y_test, y_pred)
        f1v = f1_score(y_test, y_pred, zero_division=0)
        ax.set_title("("+chr(97+idx)+") "+mn+"\nAcc="+str(round(acc,3))+"  F1="+str(round(f1v,3)), fontsize=8.5)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.suptitle("Fig. N8. Confusion Matrices — NHANES ("+best_med.title()+")", fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "n8_confusion_matrices.png")

def n9_pr_curves():
    print("N9: PR curves...")
    X = pd.read_csv(FEAT_CSV); Y = pd.read_csv(MED_CSV)
    meds = Y.columns.tolist(); best_med = meds[0]
    _, X_test, _, Y_test = train_test_split(X, Y, test_size=0.20,
        random_state=42, stratify=Y[best_med])
    y_test = Y_test[best_med].values
    baseline = y_test.mean()
    fig, ax = plt.subplots(figsize=(COL1, COL1*0.85))
    ax.axhline(baseline, color="k", linestyle="--", linewidth=0.8,
               alpha=0.5, label="Baseline (AP="+str(round(baseline,3))+")")
    for mn in MODELS:
        path = os.path.join(MODEL_DIR, best_med+"__"+mn+".pkl")
        if not os.path.exists(path): continue
        clf = joblib.load(path)
        y_prob = clf.predict_proba(X_test)[:,1]
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        ax.plot(rec, prec, linewidth=1.8, color=COLORS[mn],
                label=mn+" (AP="+str(round(ap,3))+")")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Fig. N9. Precision-Recall Curves — NHANES\n("+best_med.title()+")", pad=8)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
    fig.tight_layout()
    save(fig, "n9_pr_curves.png")

def n10_radar():
    print("N10: Radar chart...")
    df = pd.read_csv(REP_CSV)
    avg = df.groupby("model")[METRICS].mean().reindex(MODELS)
    N = len(METRICS)
    angles = [n/float(N)*2*np.pi for n in range(N)] + [0]
    fig, ax = plt.subplots(figsize=(COL1, COL1), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(MLABELS, fontsize=8)
    ax.set_ylim(0,1); ax.set_yticks([0.2,0.4,0.6,0.8,1.0])
    ax.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"], fontsize=6)
    ax.grid(color="grey", linestyle="--", linewidth=0.5, alpha=0.5)
    for mn in MODELS:
        vals = avg.loc[mn, METRICS].tolist() + [avg.loc[mn, METRICS[0]]]
        ax.plot(angles, vals, linewidth=1.5, color=COLORS[mn], label=mn)
        ax.fill(angles, vals, alpha=0.12, color=COLORS[mn])
    ax.legend(loc="upper right", bbox_to_anchor=(1.35,1.15), framealpha=0.9)
    ax.set_title("Fig. N10. Radar Chart\nNHANES Model Comparison", pad=18, fontsize=10)
    fig.tight_layout()
    save(fig, "n10_radar_chart.png")

def n11_summary_table():
    print("N11: Summary table...")
    df = pd.read_csv(REP_CSV)
    avg = df.groupby("model")[METRICS].mean().reindex(MODELS).round(4)
    avg.columns = MLABELS
    fig, ax = plt.subplots(figsize=(COL2, 1.6))
    ax.axis("off")
    tbl = ax.table(cellText=avg.values, rowLabels=avg.index,
                   colLabels=avg.columns, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5); tbl.scale(1, 1.6)
    for (r,c), cell in tbl.get_celld().items():
        if r==0 or c==-1:
            cell.set_facecolor("#2166ac"); cell.set_text_props(color="white", fontweight="bold")
        elif r%2==0: cell.set_facecolor("#f0f4f8")
        cell.set_edgecolor("white")
    for col_idx in range(len(METRICS)):
        best_row = avg[MLABELS[col_idx]].idxmax()
        best_r = MODELS.index(best_row)+1
        tbl[(best_r, col_idx)].set_facecolor("#d4edda")
        tbl[(best_r, col_idx)].set_text_props(fontweight="bold")
    ax.set_title("Fig. N11. Performance Summary — NHANES Dataset", pad=12, fontsize=10)
    fig.tight_layout()
    save(fig, "n11_summary_table.png")

def n12_dataset_comparison():
    print("N12: Dataset comparison (130-US vs NHANES)...")
    df1 = pd.read_csv("results/diabetes_130us/reports/model_comparison_improved.csv")
    df2 = pd.read_csv(REP_CSV)
    df1["dataset"] = "130-US (101,766)"
    df2["dataset"] = "NHANES (7,811)"
    metrics = ["test_auc","f1","recall","accuracy"]
    mlabels = ["AUC-ROC","F1-Score","Recall","Accuracy"]
    fig, axes = plt.subplots(1, 4, figsize=(COL2, 2.8))
    for ax, metric, label in zip(axes, metrics, mlabels):
        b1 = df1.groupby("model")[metric].mean().reindex(MODELS)
        b2 = df2.groupby("model")[metric].mean().reindex(MODELS)
        x = np.arange(len(MODELS)); w = 0.35
        ax.bar(x-w/2, b1, w, label="130-US", color="#2166ac", alpha=0.85, edgecolor="white")
        ax.bar(x+w/2, b2, w, label="NHANES", color="#1a9641", alpha=0.85, edgecolor="white")
        ax.set_xticks(x); ax.set_xticklabels(["RF","SVM","XGB"], fontsize=7)
        ax.set_title(label, fontsize=8.5); ax.set_ylim(0,1.05)
        if ax == axes[0]: ax.set_ylabel("Score")
    handles = [mpatches.Patch(color="#2166ac",label="130-US (101,766)"),
               mpatches.Patch(color="#1a9641",label="NHANES (7,811)")]
    fig.legend(handles=handles, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5,1.04), framealpha=0.9, fontsize=8)
    fig.suptitle("Fig. N12. Cross-Dataset Comparison: 130-US vs NHANES", fontsize=10, y=1.10)
    fig.tight_layout()
    save(fig, "n12_dataset_comparison.png")

def main():
    print("="*60)
    print("NHANES Research Plots")
    print("="*60)
    for f in [FEAT_CSV, MED_CSV, REP_CSV]:
        if not os.path.exists(f):
            print("MISSING: "+f)
            return
    n1_target_distribution()
    n2_feature_distributions()
    n3_correlation_heatmap()
    n4_model_comparison_bar()
    n5_auc_heatmap()
    n6_f1_heatmap()
    n7_roc_curves()
    n8_confusion_matrices()
    n9_pr_curves()
    n10_radar()
    n11_summary_table()
    n12_dataset_comparison()
    pngs = [f for f in os.listdir(OUT_DIR) if f.endswith(".png")]
    print()
    print("="*60)
    print("DONE: "+str(len(pngs))+" figures saved to "+OUT_DIR)
    print("="*60)
    for p in sorted(pngs):
        sz = os.path.getsize(os.path.join(OUT_DIR,p))//1024
        print("  "+p+"  ("+str(sz)+" KB)")

if __name__ == "__main__":
    main()
