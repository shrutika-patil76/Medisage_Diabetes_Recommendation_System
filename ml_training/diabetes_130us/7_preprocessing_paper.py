"""
Step 7: Step-by-Step Preprocessing Visualizations for IEEE Research Paper
Each figure documents one preprocessing step with before/after comparison.

Output: results/preprocessing_plots/
  step01_raw_dataset_overview.png
  step02_missing_values_raw.png
  step03_question_mark_analysis.png
  step04_age_range_conversion.png
  step05_weight_conversion.png
  step06_a1c_conversion.png
  step07_glucose_conversion.png
  step08_numeric_imputation.png
  step09_categorical_encoding.png
  step10_outlier_analysis.png
  step11_medication_binarization.png
  step12_interaction_features.png
  step13_feature_scaling.png
  step14_class_imbalance.png
  step15_smote_effect.png
  step16_final_feature_summary.png
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
})

COL1, COL2 = 3.5, 7.16
BLUE, RED, GREEN, AMBER = "#2166ac", "#d6604d", "#1a9641", "#f59e0b"
RAW = "data/diabetic_data.csv"
OUT = "results/preprocessing_plots"
os.makedirs(OUT, exist_ok=True)

MEDICATION_COLS = [
    "metformin","repaglinide","nateglinide","chlorpropamide","glimepiride",
    "glipizide","glyburide","pioglitazone","rosiglitazone","acarbose",
    "miglitol","insulin","glyburide-metformin","glipizide-metformin",
    "glimepiride-pioglitazone","metformin-rosiglitazone","metformin-pioglitazone",
]


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved -> {p}")


def load_raw():
    return pd.read_csv(RAW, low_memory=False)


# ── STEP 1: Raw Dataset Overview ──────────────────────────────────────────────
def step01_raw_overview():
    print("Step 01: Raw dataset overview...")
    df = load_raw()
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 3.0))

    # dtype distribution
    ax = axes[0]
    dtype_counts = df.dtypes.value_counts()
    dtype_labels = [str(d) for d in dtype_counts.index]
    ax.bar(dtype_labels, dtype_counts.values, color=[BLUE, RED, GREEN][:len(dtype_counts)],
           edgecolor="white", linewidth=0.5, alpha=0.85)
    ax.set_title("(a) Feature Data Types")
    ax.set_ylabel("Count")
    for i, v in enumerate(dtype_counts.values):
        ax.text(i, v + 0.3, str(v), ha="center", fontsize=8, fontweight="bold")

    # Row/col summary as text
    ax2 = axes[1]
    ax2.axis("off")
    info = [
        ["Property", "Value"],
        ["Total Records", f"{len(df):,}"],
        ["Total Features", str(len(df.columns))],
        ["Numeric Features", str(len(df.select_dtypes(include="number").columns))],
        ["Categorical Features", str(len(df.select_dtypes(include="object").columns))],
        ["Memory Usage", f"{df.memory_usage(deep=True).sum()/1024**2:.1f} MB"],
        ["Duplicate Rows", str(df.duplicated().sum())],
        ["Year Range", "1999 – 2008"],
        ["Hospitals", "130 US hospitals"],
    ]
    tbl = ax2.table(cellText=info[1:], colLabels=info[0], loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.5)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("white")
        if r == 0:
            cell.set_facecolor(BLUE)
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f0f4f8")
    ax2.set_title("(b) Dataset Summary")

    # Target distribution
    ax3 = axes[2]
    df_raw = df.copy()
    df_raw.replace("?", None, inplace=True)
    existing = [m for m in MEDICATION_COLS if m in df_raw.columns]
    rates = {m: (df_raw[m].isin(["Steady","Up","Down"])).mean()*100
             for m in existing if (df_raw[m].isin(["Steady","Up","Down"])).mean() >= 0.01}
    top5 = dict(sorted(rates.items(), key=lambda x: x[1], reverse=True)[:5])
    ax3.barh(list(top5.keys()), list(top5.values()), color=BLUE, alpha=0.85,
             edgecolor="white", linewidth=0.4)
    ax3.set_xlabel("Prescription Rate (%)")
    ax3.set_title("(c) Top-5 Medication Rates")
    for i, v in enumerate(top5.values()):
        ax3.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=7)

    fig.suptitle("Fig. Step 1. Raw Dataset Overview — Diabetes 130-US Hospitals (N=101,766)",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "step01_raw_dataset_overview.png")


# ── STEP 2: Missing Values (Raw) ──────────────────────────────────────────────
def step02_missing_raw():
    print("Step 02: Missing values in raw data...")
    df = load_raw()
    df_q = df.replace("?", None)

    miss = (df_q.isnull().sum() / len(df_q) * 100).sort_values(ascending=False)
    miss = miss[miss > 0]

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 4.0))

    ax = axes[0]
    colors = [RED if v > 40 else AMBER if v > 10 else BLUE for v in miss.values]
    ax.barh(miss.index[::-1], miss.values[::-1], color=colors[::-1],
            edgecolor="white", linewidth=0.3, alpha=0.85)
    ax.set_xlabel("Missing Values (%)")
    ax.set_title("(a) Missing % per Feature")
    ax.axvline(40, color=RED, linestyle="--", linewidth=1, alpha=0.7, label="40% threshold")
    ax.legend(fontsize=7)
    for i, v in enumerate(miss.values[::-1]):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=6)

    ax2 = axes[1]
    sample = df_q[miss.index].head(300).isnull().astype(int)
    sns.heatmap(sample.T, ax=ax2, cmap="Reds", cbar=False,
                xticklabels=False, yticklabels=True, linewidths=0)
    ax2.set_xlabel("Patient Records (300 sample)")
    ax2.set_title("(b) Missing Pattern Heatmap")
    ax2.tick_params(axis="y", labelsize=6)

    fig.suptitle("Fig. Step 2. Missing Value Analysis Before Preprocessing",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "step02_missing_values_raw.png")


# ── STEP 3: Question Mark Analysis ───────────────────────────────────────────
def step03_question_marks():
    print("Step 03: Question mark placeholder analysis...")
    df = load_raw()

    qm_counts = {}
    for col in df.select_dtypes(include="object").columns:
        c = (df[col] == "?").sum()
        if c > 0:
            qm_counts[col] = c

    qm_df = pd.Series(qm_counts).sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.2))

    ax = axes[0]
    ax.bar(range(len(qm_df)), qm_df.values, color=RED, edgecolor="white",
           linewidth=0.4, alpha=0.85)
    ax.set_xticks(range(len(qm_df)))
    ax.set_xticklabels(qm_df.index, rotation=40, ha="right", fontsize=7)
    ax.set_ylabel("Count of '?' Values")
    ax.set_title("(a) '?' Placeholder Counts per Column")
    for i, v in enumerate(qm_df.values):
        ax.text(i, v + 50, f"{v:,}", ha="center", fontsize=6.5)

    ax2 = axes[1]
    pct = (qm_df / len(df) * 100)
    wedge_colors = [RED if v > 40 else AMBER if v > 10 else BLUE for v in pct.values]
    ax2.pie(pct.values, labels=pct.index, autopct="%1.1f%%",
            colors=wedge_colors, startangle=90,
            textprops={"fontsize": 7})
    ax2.set_title("(b) Proportion of '?' per Column")

    fig.suptitle("Fig. Step 3. '?' Placeholder Analysis — Strategy: Replace with NaN",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "step03_question_mark_analysis.png")


# ── STEP 4: Age Range Conversion ─────────────────────────────────────────────
def step04_age_conversion():
    print("Step 04: Age range -> numeric...")
    df = load_raw()

    def to_mid(val):
        if pd.isna(val) or str(val).strip() in ("?",""):
            return np.nan
        s = str(val).strip().strip("[]()")
        if "-" in s:
            p = s.split("-")
            try: return (float(p[0]) + float(p[1])) / 2
            except: return np.nan
        try: return float(s)
        except: return np.nan

    age_num = df["age"].apply(to_mid)

    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.8))

    ax = axes[0]
    vc = df["age"].value_counts().sort_index()
    ax.bar(range(len(vc)), vc.values, color=BLUE, edgecolor="white",
           linewidth=0.3, alpha=0.85)
    ax.set_xticks(range(len(vc)))
    ax.set_xticklabels(vc.index, rotation=45, ha="right", fontsize=6.5)
    ax.set_title("(a) Raw Age Categories")
    ax.set_ylabel("Count")

    ax2 = axes[1]
    ax2.hist(age_num.dropna(), bins=20, color=GREEN, edgecolor="white",
             linewidth=0.4, alpha=0.85)
    ax2.axvline(age_num.median(), color=RED, linestyle="--", linewidth=1.2,
                label=f"Median={age_num.median():.0f}")
    ax2.set_title("(b) After Midpoint Conversion")
    ax2.set_xlabel("Age (years)")
    ax2.legend(fontsize=7)

    ax3 = axes[2]
    ax3.boxplot(age_num.dropna(), vert=True, patch_artist=True,
                boxprops=dict(facecolor=BLUE, alpha=0.6),
                medianprops=dict(color=RED, linewidth=2))
    ax3.set_title("(c) Age Distribution (Box)")
    ax3.set_ylabel("Age (years)")
    stats_txt = f"Mean: {age_num.mean():.1f}\nStd: {age_num.std():.1f}\nMin: {age_num.min():.0f}\nMax: {age_num.max():.0f}"
    ax3.text(1.3, age_num.median(), stats_txt, fontsize=7, va="center")

    fig.suptitle("Fig. Step 4. Age Feature: Categorical Range → Numeric Midpoint",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "step04_age_range_conversion.png")


# ── STEP 5: Weight Conversion ─────────────────────────────────────────────────
def step05_weight_conversion():
    print("Step 05: Weight conversion...")
    df = load_raw()
    df.replace("?", None, inplace=True)

    def to_mid(val):
        if pd.isna(val): return np.nan
        s = str(val).strip().strip("[]()")
        if "-" in s:
            p = s.split("-")
            try: return (float(p[0]) + float(p[1])) / 2
            except: return np.nan
        if ">" in s:
            try: return float(s.replace(">","")) + 25
            except: return np.nan
        try: return float(s)
        except: return np.nan

    w_raw = df["weight"].dropna()
    w_num = df["weight"].apply(to_mid)
    w_filled = w_num.fillna(w_num.median())

    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.8))

    ax = axes[0]
    vc = w_raw.value_counts().head(10)
    ax.barh(range(len(vc)), vc.values, color=AMBER, edgecolor="white",
            linewidth=0.3, alpha=0.85)
    ax.set_yticks(range(len(vc)))
    ax.set_yticklabels(vc.index, fontsize=7)
    ax.set_title("(a) Raw Weight (top 10)")
    ax.set_xlabel("Count")

    ax2 = axes[1]
    ax2.hist(w_num.dropna(), bins=15, color=GREEN, edgecolor="white",
             linewidth=0.4, alpha=0.85)
    ax2.set_title(f"(b) Numeric (only {(w_num.notna().mean()*100):.1f}% filled)")
    ax2.set_xlabel("Weight (lbs)")

    ax3 = axes[2]
    ax3.hist(w_filled, bins=15, color=BLUE, edgecolor="white",
             linewidth=0.4, alpha=0.85)
    ax3.axvline(w_num.median(), color=RED, linestyle="--", linewidth=1.2,
                label=f"Median fill={w_num.median():.0f}")
    ax3.set_title("(c) After Median Imputation")
    ax3.set_xlabel("Weight (lbs)")
    ax3.legend(fontsize=7)

    fig.suptitle("Fig. Step 5. Weight Feature: Range → Numeric → Median Imputation",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "step05_weight_conversion.png")


# ── STEP 6: A1C Conversion ────────────────────────────────────────────────────
def step06_a1c_conversion():
    print("Step 06: A1C conversion...")
    df = load_raw()
    df.replace("?", None, inplace=True)

    mapping = {">8": 9.0, ">7": 7.5, "Norm": 5.5, "None": np.nan}
    a1c_raw = df["A1Cresult"].value_counts()
    a1c_num = df["A1Cresult"].map(mapping)
    a1c_filled = a1c_num.fillna(a1c_num.median())

    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.8))

    ax = axes[0]
    colors_bar = [RED if k == ">8" else AMBER if k == ">7" else GREEN if k == "Norm" else "#aaa"
                  for k in a1c_raw.index]
    ax.bar(range(len(a1c_raw)), a1c_raw.values, color=colors_bar,
           edgecolor="white", linewidth=0.4, alpha=0.85)
    ax.set_xticks(range(len(a1c_raw)))
    ax.set_xticklabels(a1c_raw.index, fontsize=8)
    ax.set_title("(a) Raw A1C Categories")
    ax.set_ylabel("Count")
    for i, v in enumerate(a1c_raw.values):
        ax.text(i, v + 100, f"{v:,}", ha="center", fontsize=6.5)

    ax2 = axes[1]
    ax2.bar(["None/Missing", ">7 (7.5)", "Norm (5.5)", ">8 (9.0)"],
            [a1c_num.isna().sum(),
             (a1c_num == 7.5).sum(),
             (a1c_num == 5.5).sum(),
             (a1c_num == 9.0).sum()],
            color=[RED, AMBER, GREEN, "#8B0000"],
            edgecolor="white", linewidth=0.4, alpha=0.85)
    ax2.set_title("(b) Mapped Numeric Values")
    ax2.set_ylabel("Count")
    fill_pct = a1c_num.notna().mean() * 100
    ax2.set_xlabel(f"Only {fill_pct:.1f}% of records have A1C")

    ax3 = axes[2]
    ax3.hist(a1c_filled, bins=10, color=BLUE, edgecolor="white",
             linewidth=0.4, alpha=0.85)
    ax3.axvline(a1c_num.median(), color=RED, linestyle="--", linewidth=1.2,
                label=f"Median={a1c_num.median():.1f}%")
    ax3.set_title("(c) After Median Imputation")
    ax3.set_xlabel("HbA1c (%)")
    ax3.legend(fontsize=7)

    fig.suptitle("Fig. Step 6. HbA1c Feature: Categorical → Numeric → Median Imputation",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "step06_a1c_conversion.png")


# ── STEP 7: Glucose Conversion ────────────────────────────────────────────────
def step07_glucose_conversion():
    print("Step 07: Glucose conversion...")
    df = load_raw()
    df.replace("?", None, inplace=True)

    mapping = {">300": 350.0, ">200": 250.0, "Norm": 100.0, "None": np.nan}
    g_raw = df["max_glu_serum"].value_counts()
    g_num = df["max_glu_serum"].map(mapping)
    g_filled = g_num.fillna(g_num.median())

    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.8))

    ax = axes[0]
    ax.bar(range(len(g_raw)), g_raw.values,
           color=[RED, AMBER, GREEN, "#aaa"][:len(g_raw)],
           edgecolor="white", linewidth=0.4, alpha=0.85)
    ax.set_xticks(range(len(g_raw)))
    ax.set_xticklabels(g_raw.index, fontsize=8)
    ax.set_title("(a) Raw Glucose Categories")
    ax.set_ylabel("Count")
    for i, v in enumerate(g_raw.values):
        ax.text(i, v + 200, f"{v:,}", ha="center", fontsize=6.5)

    ax2 = axes[1]
    fill_pct = g_num.notna().mean() * 100
    ax2.pie([g_num.notna().sum(), g_num.isna().sum()],
            labels=[f"Available\n({fill_pct:.1f}%)", f"Missing\n({100-fill_pct:.1f}%)"],
            colors=[BLUE, "#ddd"], autopct="%1.1f%%",
            textprops={"fontsize": 8})
    ax2.set_title("(b) Data Availability")

    ax3 = axes[2]
    ax3.hist(g_filled, bins=8, color=GREEN, edgecolor="white",
             linewidth=0.4, alpha=0.85)
    ax3.axvline(g_num.median(), color=RED, linestyle="--", linewidth=1.2,
                label=f"Median={g_num.median():.0f} mg/dL")
    ax3.set_title("(c) After Median Imputation")
    ax3.set_xlabel("Glucose (mg/dL)")
    ax3.legend(fontsize=7)

    fig.suptitle("Fig. Step 7. Glucose Serum: Categorical → Numeric → Median Imputation",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "step07_glucose_conversion.png")
