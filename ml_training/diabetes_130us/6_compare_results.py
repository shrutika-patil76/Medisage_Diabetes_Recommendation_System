"""
Step 6: Before vs After SMOTE — Comparison Plots
Generates IEEE-format figures comparing baseline vs improved models.

Figures saved to results/paper_plots/:
  fig17_before_after_f1.png       - F1 improvement per medication
  fig18_before_after_auc.png      - AUC improvement per medication
  fig19_before_after_recall.png   - Recall improvement (most impacted)
  fig20_overall_comparison.png    - Grouped bar: all metrics, all models
  fig21_improvement_heatmap.png   - Delta heatmap (improved - baseline)
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif":  ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
})

COL1 = 3.5
COL2 = 7.16
COLORS = {"RandomForest": "#2166ac", "SVM": "#d6604d", "XGBoost": "#1a9641"}
MODELS = ["RandomForest", "SVM", "XGBoost"]
OUT_DIR = "results/paper_plots"
BASE_CSV = "results/reports/model_comparison.csv"
IMP_CSV  = "results/reports/model_comparison_improved.csv"

os.makedirs(OUT_DIR, exist_ok=True)


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {path}")


def load_data():
    base = pd.read_csv(BASE_CSV)
    imp  = pd.read_csv(IMP_CSV)
    base["version"] = "Baseline"
    imp["version"]  = "Improved (SMOTE)"
    return base, imp


# ── Fig 17: F1 Before vs After per medication ─────────────────────────────────
def fig17_f1_comparison(base, imp):
    print("Fig 17: F1 before/after...")
    meds = base["medication"].unique()

    # Best F1 per medication per version
    b = base.groupby("medication")["f1"].max().reindex(meds)
    i = imp.groupby("medication")["f1"].max().reindex(meds)
    delta = (i - b).sort_values(ascending=True)
    meds_sorted = delta.index.tolist()

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.4))

    # Left: grouped bar
    ax = axes[0]
    x = np.arange(len(meds_sorted))
    w = 0.35
    ax.barh(x - w/2, b[meds_sorted], w, label="Baseline",
            color="#aec7e8", edgecolor="white", linewidth=0.4)
    ax.barh(x + w/2, i[meds_sorted], w, label="SMOTE+Tuned",
            color="#2166ac", edgecolor="white", linewidth=0.4)
    ax.set_yticks(x)
    ax.set_yticklabels(meds_sorted, fontsize=7.5)
    ax.set_xlabel("F1-Score")
    ax.set_title("(a) F1-Score Comparison", fontsize=9)
    ax.legend(framealpha=0.9)
    ax.set_xlim(0, 1.0)

    # Right: delta bar
    ax2 = axes[1]
    colors = ["#1a9641" if v >= 0 else "#d6604d" for v in delta.values]
    ax2.barh(range(len(delta)), delta.values, color=colors,
             edgecolor="white", linewidth=0.4, alpha=0.85)
    ax2.set_yticks(range(len(delta)))
    ax2.set_yticklabels(delta.index, fontsize=7.5)
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_xlabel("ΔF1 (Improved − Baseline)")
    ax2.set_title("(b) F1 Improvement", fontsize=9)
    for idx, val in enumerate(delta.values):
        ax2.text(val + (0.003 if val >= 0 else -0.003), idx,
                 f"{val:+.3f}", va="center",
                 ha="left" if val >= 0 else "right", fontsize=6.5)

    fig.suptitle("Fig. 17. F1-Score: Baseline vs SMOTE+Tuned (Best Model per Medication)",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "fig17_before_after_f1.png")


# ── Fig 18: AUC Before vs After ───────────────────────────────────────────────
def fig18_auc_comparison(base, imp):
    print("Fig 18: AUC before/after...")
    meds = base["medication"].unique()
    b = base.groupby("medication")["test_auc"].max().reindex(meds)
    i = imp.groupby("medication")["test_auc"].max().reindex(meds)
    delta = (i - b).sort_values(ascending=True)
    meds_sorted = delta.index.tolist()

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.4))

    ax = axes[0]
    x = np.arange(len(meds_sorted))
    w = 0.35
    ax.barh(x - w/2, b[meds_sorted], w, label="Baseline",
            color="#fdae6b", edgecolor="white", linewidth=0.4)
    ax.barh(x + w/2, i[meds_sorted], w, label="SMOTE+Tuned",
            color="#e6550d", edgecolor="white", linewidth=0.4)
    ax.set_yticks(x)
    ax.set_yticklabels(meds_sorted, fontsize=7.5)
    ax.set_xlabel("AUC-ROC")
    ax.set_title("(a) AUC-ROC Comparison", fontsize=9)
    ax.legend(framealpha=0.9)
    ax.set_xlim(0.5, 1.0)

    ax2 = axes[1]
    colors = ["#1a9641" if v >= 0 else "#d6604d" for v in delta.values]
    ax2.barh(range(len(delta)), delta.values, color=colors,
             edgecolor="white", linewidth=0.4, alpha=0.85)
    ax2.set_yticks(range(len(delta)))
    ax2.set_yticklabels(delta.index, fontsize=7.5)
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_xlabel("ΔAUC (Improved − Baseline)")
    ax2.set_title("(b) AUC Improvement", fontsize=9)
    for idx, val in enumerate(delta.values):
        ax2.text(val + (0.001 if val >= 0 else -0.001), idx,
                 f"{val:+.3f}", va="center",
                 ha="left" if val >= 0 else "right", fontsize=6.5)

    fig.suptitle("Fig. 18. AUC-ROC: Baseline vs SMOTE+Tuned",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "fig18_before_after_auc.png")


# ── Fig 19: Recall Before vs After ───────────────────────────────────────────
def fig19_recall_comparison(base, imp):
    print("Fig 19: Recall before/after...")
    meds = base["medication"].unique()
    b = base.groupby("medication")["recall"].max().reindex(meds)
    i = imp.groupby("medication")["recall"].max().reindex(meds)
    delta = (i - b).sort_values(ascending=True)
    meds_sorted = delta.index.tolist()

    fig, ax = plt.subplots(figsize=(COL2, 3.2))
    x = np.arange(len(meds_sorted))
    w = 0.35
    ax.bar(x - w/2, b[meds_sorted], w, label="Baseline",
           color="#c7e9c0", edgecolor="white", linewidth=0.4)
    ax.bar(x + w/2, i[meds_sorted], w, label="SMOTE+Tuned",
           color="#1a9641", edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(meds_sorted, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel("Recall (Sensitivity)")
    ax.set_title("Fig. 19. Recall: Baseline vs SMOTE+Tuned\n"
                 "(Critical metric — correctly identifying prescribed medications)", pad=8)
    ax.legend(framealpha=0.9)
    ax.set_ylim(0, 1.1)

    for xi, (bv, iv) in enumerate(zip(b[meds_sorted], i[meds_sorted])):
        d = iv - bv
        color = "#1a9641" if d >= 0 else "#d6604d"
        ax.text(xi + w/2, iv + 0.02, f"{d:+.2f}", ha="center",
                fontsize=6.5, color=color, fontweight="bold")

    fig.tight_layout()
    save(fig, "fig19_before_after_recall.png")


# ── Fig 20: Overall model comparison (all metrics, both versions) ─────────────
def fig20_overall_comparison(base, imp):
    print("Fig 20: Overall comparison...")
    metrics = ["test_auc", "f1", "recall", "precision", "accuracy"]
    mlabels = ["AUC-ROC", "F1-Score", "Recall", "Precision", "Accuracy"]

    b_avg = base.groupby("model")[metrics].mean().reindex(MODELS)
    i_avg = imp.groupby("model")[metrics].mean().reindex(MODELS)

    fig, axes = plt.subplots(1, len(metrics), figsize=(COL2, 2.8))
    for ax, metric, label in zip(axes, metrics, mlabels):
        x = np.arange(len(MODELS))
        w = 0.35
        ax.bar(x - w/2, b_avg[metric], w, color="#aec7e8",
               edgecolor="white", linewidth=0.4, label="Baseline")
        ax.bar(x + w/2, i_avg[metric], w, color="#2166ac",
               edgecolor="white", linewidth=0.4, label="SMOTE+Tuned")
        ax.set_xticks(x)
        ax.set_xticklabels(["RF", "SVM", "XGB"], fontsize=7)
        ax.set_title(label, fontsize=8.5)
        ax.set_ylim(0, 1.05)
        if ax == axes[0]:
            ax.set_ylabel("Score")
        # Annotate improvement
        for xi, model in enumerate(MODELS):
            bv = b_avg.loc[model, metric]
            iv = i_avg.loc[model, metric]
            d  = iv - bv
            if abs(d) > 0.005:
                color = "#1a9641" if d > 0 else "#d6604d"
                ax.text(xi + w/2, iv + 0.02, f"{d:+.2f}",
                        ha="center", fontsize=5.5, color=color, fontweight="bold")

    handles = [
        mpatches.Patch(color="#aec7e8", label="Baseline"),
        mpatches.Patch(color="#2166ac", label="SMOTE+Tuned"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.04), framealpha=0.9, fontsize=8)
    fig.suptitle("Fig. 20. Overall Model Performance: Baseline vs SMOTE+Tuned",
                 fontsize=10, y=1.10)
    fig.tight_layout()
    save(fig, "fig20_overall_comparison.png")


# ── Fig 21: Improvement delta heatmap ────────────────────────────────────────
def fig21_improvement_heatmap(base, imp):
    print("Fig 21: Improvement heatmap...")
    metrics = ["test_auc", "f1", "recall", "precision", "accuracy"]
    mlabels = ["AUC", "F1", "Recall", "Precision", "Accuracy"]

    rows = []
    for model in MODELS:
        for med in base["medication"].unique():
            b_row = base[(base.model == model) & (base.medication == med)]
            i_row = imp[(imp.model == model) & (imp.medication == med)]
            if b_row.empty or i_row.empty:
                continue
            delta = {m: round(float(i_row[m].values[0]) - float(b_row[m].values[0]), 4)
                     for m in metrics}
            delta["model"] = model
            delta["medication"] = med
            rows.append(delta)

    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(COL2, 4.5))
    for ax, model in zip(axes, MODELS):
        sub = df[df.model == model].set_index("medication")[metrics]
        sub.columns = mlabels
        sns.heatmap(sub, ax=ax, cmap="RdYlGn", center=0,
                    annot=True, fmt=".3f", annot_kws={"size": 7},
                    linewidths=0.4, linecolor="white",
                    cbar_kws={"shrink": 0.6},
                    vmin=-0.15, vmax=0.15)
        ax.set_title(f"({chr(97 + MODELS.index(model))}) {model}", fontsize=9)
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelsize=7.5)
        ax.tick_params(axis="y", labelsize=7.5)

    fig.suptitle("Fig. 21. Performance Delta Heatmap (SMOTE+Tuned − Baseline)\n"
                 "Green = improvement, Red = degradation",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "fig21_improvement_heatmap.png")


# ── Fig 22: Summary comparison table ─────────────────────────────────────────
def fig22_summary_table(base, imp):
    print("Fig 22: Summary comparison table...")
    metrics = ["test_auc", "f1", "recall", "precision", "accuracy"]
    mlabels = ["AUC-ROC", "F1-Score", "Recall", "Precision", "Accuracy"]

    b_avg = base.groupby("model")[metrics].mean().reindex(MODELS).round(4)
    i_avg = imp.groupby("model")[metrics].mean().reindex(MODELS).round(4)

    # Build combined table
    rows, row_labels = [], []
    for model in MODELS:
        rows.append(b_avg.loc[model].values)
        row_labels.append(f"{model} (Base)")
        rows.append(i_avg.loc[model].values)
        row_labels.append(f"{model} (SMOTE)")

    fig, ax = plt.subplots(figsize=(COL2, 3.0))
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        rowLabels=row_labels,
        colLabels=mlabels,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.7)

    # Style
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("white")
        if r == 0:
            cell.set_facecolor("#2166ac")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == -1:
            # Row label — color by model
            model_name = row_labels[r - 1].split(" ")[0]
            is_smote   = "SMOTE" in row_labels[r - 1]
            base_color = {"RandomForest": "#d0e4f7",
                          "SVM":          "#fde0d9",
                          "XGBoost":      "#d4edda"}
            smote_color= {"RandomForest": "#2166ac",
                          "SVM":          "#d6604d",
                          "XGBoost":      "#1a9641"}
            cell.set_facecolor(smote_color[model_name] if is_smote else base_color[model_name])
            if is_smote:
                cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f7f7f7")

    # Highlight best per column
    for col_idx in range(len(metrics)):
        best_val = max(row[col_idx] for row in rows)
        for row_idx, row in enumerate(rows):
            if row[col_idx] == best_val:
                tbl[(row_idx + 1, col_idx)].set_facecolor("#ffffb2")
                tbl[(row_idx + 1, col_idx)].set_text_props(fontweight="bold")

    ax.set_title("Fig. 22. Comprehensive Performance Comparison: Baseline vs SMOTE+Tuned",
                 pad=14, fontsize=10)
    fig.tight_layout()
    save(fig, "fig22_summary_comparison_table.png")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("Comparison Plots: Baseline vs SMOTE+Tuned")
    print("=" * 65)

    for f in [BASE_CSV, IMP_CSV]:
        if not os.path.exists(f):
            print(f"ERROR: Missing {f}")
            print("Run: python ml_training/3_train_models.py")
            print("Then: python ml_training/5_train_improved.py")
            return

    base, imp = load_data()

    fig17_f1_comparison(base, imp)
    fig18_auc_comparison(base, imp)
    fig19_recall_comparison(base, imp)
    fig20_overall_comparison(base, imp)
    fig21_improvement_heatmap(base, imp)
    fig22_summary_table(base, imp)

    # Print numeric summary
    print("\n" + "=" * 65)
    print("IMPROVEMENT SUMMARY")
    print("=" * 65)
    metrics = ["test_auc", "f1", "recall", "precision", "accuracy"]
    mlabels = ["AUC", "F1", "Recall", "Precision", "Accuracy"]
    b_avg = base.groupby("model")[metrics].mean().reindex(MODELS)
    i_avg = imp.groupby("model")[metrics].mean().reindex(MODELS)

    print(f"\n  {'Model':<14}  {'Metric':<10}  {'Before':>7}  {'After':>7}  {'Delta':>7}")
    print("  " + "-" * 52)
    for model in MODELS:
        for metric, label in zip(metrics, mlabels):
            bv = b_avg.loc[model, metric]
            iv = i_avg.loc[model, metric]
            d  = iv - bv
            flag = " ▲" if d > 0.005 else (" ▼" if d < -0.005 else "  ")
            print(f"  {model:<14}  {label:<10}  {bv:>7.4f}  {iv:>7.4f}  {d:>+7.4f}{flag}")
        print()

    print(f"\n  Figures saved to: {OUT_DIR}/")


if __name__ == "__main__":
    main()
