"""
====================================================================
  Student Performance - End-to-End Exploratory Data Analysis
====================================================================
  Author  : EDA Portfolio Project
  Dataset : Student Performance Dataset (synthetic, kaggle-style)
  Python  : 3.8+
====================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import os, sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend for script mode
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import missingno as msno

# ── Paths ──────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
DATA   = os.path.join(BASE, "dataset")
VIS    = os.path.join(BASE, "visuals")
HIST   = os.path.join(VIS, "histograms")
HEAT   = os.path.join(VIS, "heatmaps")
SCAT   = os.path.join(VIS, "scatterplots")
BOX    = os.path.join(VIS, "boxplots")
DASH   = os.path.join(VIS, "dashboards")
REPORT = os.path.join(BASE, "reports")

for d in [DATA, HIST, HEAT, SCAT, BOX, DASH, REPORT]:
    os.makedirs(d, exist_ok=True)

# ── Palette & Style ────────────────────────────────────────────────
PALETTE   = ["#2D6A9F", "#E8A838", "#3CB371", "#E05C5C", "#9B59B6", "#1ABC9C"]
DARK_BG   = "#0F1923"
CARD_BG   = "#162030"
TEXT_CLR  = "#E8EDF2"
ACCENT    = "#2D6A9F"

sns.set_theme(style="darkgrid", palette=PALETTE)
plt.rcParams.update({
    "figure.facecolor" : DARK_BG,
    "axes.facecolor"   : CARD_BG,
    "axes.edgecolor"   : "#2A3A4A",
    "axes.labelcolor"  : TEXT_CLR,
    "xtick.color"      : TEXT_CLR,
    "ytick.color"      : TEXT_CLR,
    "text.color"       : TEXT_CLR,
    "grid.color"       : "#1E2E3E",
    "grid.linewidth"   : 0.6,
    "font.family"      : "DejaVu Sans",
    "font.size"        : 11,
    "axes.titlesize"   : 14,
    "axes.titleweight" : "bold",
    "legend.facecolor" : CARD_BG,
    "legend.edgecolor" : "#2A3A4A",
})

SCORE_COLS = ["math_score", "reading_score", "writing_score"]
CAT_COLS   = ["gender", "race_ethnicity", "parental_level_of_education",
              "lunch", "test_preparation_course"]

# ══════════════════════════════════════════════════════════════════
# 1. DATA LOADING & INSPECTION
# ══════════════════════════════════════════════════════════════════

def load_and_inspect(filepath: str) -> pd.DataFrame:
    """Load raw CSV and print a full inspection report."""
    print("\n" + "═"*60)
    print("  STEP 1 — DATA LOADING & INSPECTION")
    print("═"*60)

    df = pd.read_csv(filepath)

    print(f"\n📦  Shape          : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"\n📋  Column dtypes :\n{df.dtypes.to_string()}")
    print(f"\n📊  First 5 rows  :\n{df.head().to_string()}")
    print(f"\n📈  Summary stats :\n{df.describe(include='all').to_string()}")

    miss = df.isnull().sum()
    miss_pct = (miss / len(df) * 100).round(2)
    miss_df = pd.DataFrame({"Missing": miss, "Missing %": miss_pct})
    print(f"\n❓  Missing values:\n{miss_df[miss_df['Missing'] > 0].to_string()}")

    dupes = df.duplicated().sum()
    print(f"\n🔁  Duplicate rows: {dupes}")

    for col in CAT_COLS:
        print(f"\n🏷   Unique '{col}': {df[col].nunique()} → {df[col].unique().tolist()}")

    return df


# ══════════════════════════════════════════════════════════════════
# 2. DATA CLEANING & PREPROCESSING
# ══════════════════════════════════════════════════════════════════

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values, duplicates, type fixes, and outliers."""
    print("\n" + "═"*60)
    print("  STEP 2 — DATA CLEANING & PREPROCESSING")
    print("═"*60)

    before = df.shape[0]

    # ── Remove duplicates ─────────────────────────────────────────
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"✅  Removed duplicates : {before - df.shape[0]} rows dropped")

    # ── Fill missing numeric scores with median per group ─────────
    for col in SCORE_COLS:
        n_miss = df[col].isnull().sum()
        if n_miss:
            med = df[col].median()
            df[col].fillna(med, inplace=True)
            print(f"✅  Filled {n_miss} NaN in '{col}' with median={med:.1f}")

    # ── Cap extreme outliers (Winsorize at 1st / 99th pct) ────────
    for col in SCORE_COLS:
        lo, hi = df[col].quantile([0.01, 0.99])
        clipped = ((df[col] < lo) | (df[col] > hi)).sum()
        df[col] = df[col].clip(lo, hi)
        if clipped:
            print(f"✅  Clipped {clipped} outliers in '{col}'  [{lo:.0f}, {hi:.0f}]")

    # ── Standardise column names ──────────────────────────────────
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # ── Derived features ──────────────────────────────────────────
    df["avg_score"]   = df[SCORE_COLS].mean(axis=1).round(2)
    df["total_score"] = df[SCORE_COLS].sum(axis=1)
    df["pass_fail"]   = (df["avg_score"] >= 50).map({True: "Pass", False: "Fail"})
    df["grade"] = pd.cut(df["avg_score"],
                         bins=[0, 49, 59, 69, 79, 89, 100],
                         labels=["F", "D", "C", "B", "A", "A+"])

    edu_order = ["some high school", "high school", "some college",
                 "associate's degree", "bachelor's degree", "master's degree"]
    df["parental_edu_rank"] = df["parental_level_of_education"].map(
        {e: i for i, e in enumerate(edu_order)})

    print(f"\n✅  Derived columns added : avg_score, total_score, pass_fail, grade, parental_edu_rank")
    print(f"✅  Final cleaned shape   : {df.shape}")

    df.to_csv(os.path.join(DATA, "cleaned_data.csv"), index=False)
    print(f"💾  Saved → dataset/cleaned_data.csv")
    return df


# ══════════════════════════════════════════════════════════════════
# 3. STATISTICAL ANALYSIS
# ══════════════════════════════════════════════════════════════════

def statistical_analysis(df: pd.DataFrame) -> dict:
    """Compute descriptive statistics, correlations, skew/kurtosis."""
    print("\n" + "═"*60)
    print("  STEP 3 — STATISTICAL ANALYSIS")
    print("═"*60)

    stats_dict = {}

    # ── Descriptive ──────────────────────────────────────────────
    desc = df[SCORE_COLS + ["avg_score"]].describe().T
    desc["median"]   = df[SCORE_COLS + ["avg_score"]].median()
    desc["mode"]     = df[SCORE_COLS + ["avg_score"]].mode().iloc[0]
    desc["skewness"] = df[SCORE_COLS + ["avg_score"]].skew()
    desc["kurtosis"] = df[SCORE_COLS + ["avg_score"]].kurtosis()
    desc["variance"] = df[SCORE_COLS + ["avg_score"]].var()
    stats_dict["descriptive"] = desc

    print("\n📐  Descriptive Statistics:")
    print(desc[["mean","median","mode","std","min","max","skewness","kurtosis"]].to_string())

    # ── Correlation matrix ────────────────────────────────────────
    corr = df[SCORE_COLS + ["avg_score", "parental_edu_rank"]].corr()
    stats_dict["correlation"] = corr
    print("\n🔗  Correlation Matrix:")
    print(corr.to_string())

    # ── Normality test (Shapiro-Wilk on sample) ───────────────────
    print("\n🔬  Shapiro-Wilk Normality Test (sample n=200):")
    for col in SCORE_COLS:
        sample = df[col].dropna().sample(min(200, len(df)), random_state=42)
        stat, p = stats.shapiro(sample)
        print(f"   {col:20s}  W={stat:.4f}  p={p:.4f}  {'Normal ✅' if p>0.05 else 'Non-normal ⚠'}")

    # ── T-test: gender vs math score ─────────────────────────────
    male   = df[df["gender"] == "male"]["math_score"]
    female = df[df["gender"] == "female"]["math_score"]
    t, p   = stats.ttest_ind(male, female)
    print(f"\n📊  T-test (math_score male vs female): t={t:.3f}  p={p:.4f}  "
          f"{'Significant ✅' if p<0.05 else 'Not significant'}")

    stats_dict["ttest_gender_math"] = {"t": t, "p": p}
    return stats_dict


# ══════════════════════════════════════════════════════════════════
# 4. VISUALISATIONS
# ══════════════════════════════════════════════════════════════════

def _save(fig, folder, name):
    path = os.path.join(folder, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   💾  Saved → {os.path.relpath(path, BASE)}")
    return path


def plot_missing_values(df: pd.DataFrame):
    print("\n── Missing-value matrix")
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=DARK_BG)
    msno.matrix(df[SCORE_COLS], ax=ax, color=(0.18, 0.42, 0.62), fontsize=10)
    ax.set_title("Missing Value Matrix — Score Columns", color=TEXT_CLR)
    _save(fig, HIST, "missing_value_matrix.png")


def plot_score_distributions(df: pd.DataFrame):
    """Histogram + KDE for each score."""
    print("\n── Score distributions (histograms)")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor=DARK_BG)
    fig.suptitle("Score Distributions with KDE", fontsize=16, color=TEXT_CLR, y=1.02)

    colors = PALETTE[:3]
    for ax, col, clr in zip(axes, SCORE_COLS, colors):
        sns.histplot(df[col], kde=True, ax=ax, color=clr, alpha=0.75,
                     edgecolor="none", bins=25)
        ax.axvline(df[col].mean(),   color="#FFD700", lw=1.5, ls="--", label=f"Mean {df[col].mean():.1f}")
        ax.axvline(df[col].median(), color="#FF6B6B", lw=1.5, ls=":",  label=f"Median {df[col].median():.1f}")
        ax.set_title(col.replace("_", " ").title(), color=TEXT_CLR)
        ax.set_xlabel("Score", color=TEXT_CLR)
        ax.set_ylabel("Count",  color=TEXT_CLR)
        ax.legend(fontsize=9)

    plt.tight_layout()
    _save(fig, HIST, "score_distributions.png")


def plot_avg_score_histogram(df: pd.DataFrame):
    print("\n── Avg score histogram")
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=DARK_BG)
    sns.histplot(df["avg_score"], kde=True, ax=ax, color=PALETTE[0], bins=30, alpha=0.8, edgecolor="none")
    ax.axvline(df["avg_score"].mean(), color="#FFD700", lw=2, ls="--", label=f"Mean {df['avg_score'].mean():.1f}")
    ax.set_title("Average Score Distribution", color=TEXT_CLR)
    ax.set_xlabel("Average Score")
    ax.set_ylabel("Count")
    ax.legend()
    _save(fig, HIST, "avg_score_histogram.png")


def plot_countplots(df: pd.DataFrame):
    print("\n── Countplots for categorical variables")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor=DARK_BG)
    fig.suptitle("Categorical Feature Distributions", fontsize=15, color=TEXT_CLR)

    cats = ["gender", "lunch", "test_preparation_course"]
    for ax, cat, clr in zip(axes, cats, PALETTE):
        order = df[cat].value_counts().index
        sns.countplot(data=df, x=cat, ax=ax, palette=[clr, "#3A5068"], order=order, edgecolor="none")
        ax.set_title(cat.replace("_", " ").title(), color=TEXT_CLR)
        ax.set_xlabel("")
        for p in ax.patches:
            ax.annotate(f'{int(p.get_height())}',
                        (p.get_x() + p.get_width()/2., p.get_height()),
                        ha='center', va='bottom', color=TEXT_CLR, fontsize=9)

    plt.tight_layout()
    _save(fig, HIST, "categorical_countplots.png")


def plot_race_distribution(df: pd.DataFrame):
    print("\n── Race/ethnicity distribution")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=DARK_BG)
    fig.suptitle("Race / Ethnicity Distribution", fontsize=15, color=TEXT_CLR)

    order = df["race_ethnicity"].value_counts().index
    sns.countplot(data=df, x="race_ethnicity", order=order, palette=PALETTE, ax=axes[0], edgecolor="none")
    axes[0].set_title("Count by Group")

    sizes = df["race_ethnicity"].value_counts()
    axes[1].pie(sizes, labels=sizes.index, autopct="%1.1f%%", colors=PALETTE,
                startangle=140, textprops={"color": TEXT_CLR})
    axes[1].set_title("Proportion by Group")

    plt.tight_layout()
    _save(fig, HIST, "race_distribution.png")


def plot_grade_distribution(df: pd.DataFrame):
    print("\n── Grade distribution")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=DARK_BG)
    fig.suptitle("Grade & Pass/Fail Distribution", fontsize=15, color=TEXT_CLR)

    grade_order = ["F","D","C","B","A","A+"]
    grade_counts = df["grade"].value_counts().reindex(grade_order, fill_value=0)
    axes[0].bar(grade_counts.index, grade_counts.values,
                color=["#E05C5C","#E8943A","#E8D83A","#3CB371","#2D6A9F","#9B59B6"],
                edgecolor="none")
    axes[0].set_title("Grade Distribution")
    for i, v in enumerate(grade_counts.values):
        axes[0].text(i, v + 2, str(v), ha="center", color=TEXT_CLR, fontsize=9)

    pf = df["pass_fail"].value_counts()
    axes[1].pie(pf, labels=pf.index, autopct="%1.1f%%",
                colors=["#3CB371","#E05C5C"], startangle=90,
                textprops={"color": TEXT_CLR}, wedgeprops={"edgecolor":"none"})
    axes[1].set_title("Pass / Fail Split")

    plt.tight_layout()
    _save(fig, HIST, "grade_pass_fail.png")


def plot_boxplots(df: pd.DataFrame):
    """Boxplots: scores by gender, lunch, test_prep."""
    print("\n── Boxplots")

    for cat, fname in [("gender", "boxplot_gender"),
                       ("lunch",  "boxplot_lunch"),
                       ("test_preparation_course", "boxplot_test_prep")]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=DARK_BG)
        fig.suptitle(f"Score Distribution by {cat.replace('_',' ').title()}", fontsize=14, color=TEXT_CLR)

        for ax, col, clr in zip(axes, SCORE_COLS, PALETTE):
            sns.boxplot(data=df, x=cat, y=col, ax=ax,
                        palette=PALETTE, linewidth=1.2, flierprops=dict(marker='o', markersize=3, alpha=0.4))
            ax.set_title(col.replace("_"," ").title())
            ax.set_xlabel("")

        plt.tight_layout()
        _save(fig, BOX, f"{fname}.png")

    # Violin plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=DARK_BG)
    fig.suptitle("Violin Plots — Scores by Gender", fontsize=14, color=TEXT_CLR)
    for ax, col, clr in zip(axes, SCORE_COLS, PALETTE):
        sns.violinplot(data=df, x="gender", y=col, ax=ax,
                       palette=[PALETTE[0], PALETTE[3]], inner="box", linewidth=0.8)
        ax.set_title(col.replace("_"," ").title())
    plt.tight_layout()
    _save(fig, BOX, "violin_gender.png")


def plot_correlation_heatmap(df: pd.DataFrame):
    print("\n── Correlation heatmap")
    numeric = df[SCORE_COLS + ["avg_score","total_score","parental_edu_rank"]]
    corr = numeric.corr()

    fig, ax = plt.subplots(figsize=(9, 7), facecolor=DARK_BG)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=cmap,
                linewidths=0.5, linecolor="#1A2A3A", ax=ax,
                cbar_kws={"shrink": 0.8}, vmin=-1, vmax=1)
    ax.set_title("Correlation Heatmap", color=TEXT_CLR, pad=12)
    plt.tight_layout()
    _save(fig, HEAT, "correlation_heatmap.png")


def plot_pairplot(df: pd.DataFrame):
    print("\n── Pairplot")
    g = sns.pairplot(df[SCORE_COLS + ["gender"]].dropna(),
                     hue="gender", palette={"male": PALETTE[0], "female": PALETTE[3]},
                     diag_kind="kde", plot_kws={"alpha": 0.5, "s": 20})
    g.fig.suptitle("Pairplot — Score Columns by Gender", y=1.02, color=TEXT_CLR)
    g.fig.patch.set_facecolor(DARK_BG)
    for ax in g.axes.flatten():
        if ax:
            ax.set_facecolor(CARD_BG)
    g.fig.savefig(os.path.join(SCAT, "pairplot.png"), dpi=130,
                  bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"   💾  Saved → visuals/scatterplots/pairplot.png")


def plot_scatterplots(df: pd.DataFrame):
    print("\n── Scatterplots")

    pairs = [("math_score","reading_score"), ("math_score","writing_score"),
             ("reading_score","writing_score")]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor=DARK_BG)
    fig.suptitle("Score Correlations (Scatter)", fontsize=14, color=TEXT_CLR)
    for ax, (x, y), clr in zip(axes, pairs, PALETTE):
        sns.scatterplot(data=df, x=x, y=y, ax=ax, alpha=0.45,
                        color=clr, s=18, edgecolor="none")
        # Regression line
        m, b, r, p, _ = stats.linregress(df[x].dropna(), df[y].dropna())
        xr = np.linspace(df[x].min(), df[x].max(), 100)
        ax.plot(xr, m*xr+b, color="#FFD700", lw=1.5, label=f"r={r:.2f}")
        ax.set_title(f"{x.split('_')[0].title()} vs {y.split('_')[0].title()}")
        ax.legend(fontsize=9)
    plt.tight_layout()
    _save(fig, SCAT, "score_scatter_triptych.png")


def plot_parental_edu_impact(df: pd.DataFrame):
    print("\n── Parental education impact")
    edu_order = ["some high school","high school","some college",
                 "associate's degree","bachelor's degree","master's degree"]

    mean_scores = df.groupby("parental_level_of_education")[SCORE_COLS].mean().reindex(edu_order)

    fig, ax = plt.subplots(figsize=(12, 6), facecolor=DARK_BG)
    x = np.arange(len(edu_order))
    w = 0.25
    for i, (col, clr) in enumerate(zip(SCORE_COLS, PALETTE)):
        ax.bar(x + i*w, mean_scores[col], w, label=col.replace("_"," ").title(),
               color=clr, alpha=0.85, edgecolor="none")

    ax.set_xticks(x + w)
    ax.set_xticklabels([e.replace("'s","s") for e in edu_order],
                       rotation=18, ha="right", fontsize=9)
    ax.set_title("Average Scores by Parental Education Level", fontsize=14, color=TEXT_CLR)
    ax.set_ylabel("Mean Score")
    ax.legend()
    plt.tight_layout()
    _save(fig, BOX, "parental_edu_impact.png")


def plot_line_charts(df: pd.DataFrame):
    """Line chart: avg score vs parental edu rank (trend)."""
    print("\n── Line chart — trend by education rank")
    trend = df.groupby("parental_edu_rank")[SCORE_COLS + ["avg_score"]].mean().reset_index()
    edu_labels = ["Some HS","High School","Some College","Associate","Bachelor","Master"]

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=DARK_BG)
    for col, clr in zip(SCORE_COLS + ["avg_score"], PALETTE):
        ax.plot(trend["parental_edu_rank"], trend[col], marker="o",
                color=clr, lw=2, markersize=6, label=col.replace("_"," ").title())
    ax.set_xticks(range(6))
    ax.set_xticklabels(edu_labels, rotation=12, ha="right")
    ax.set_title("Score Trend by Parental Education Level", fontsize=14, color=TEXT_CLR)
    ax.set_ylabel("Mean Score")
    ax.legend(ncol=2)
    plt.tight_layout()
    _save(fig, SCAT, "line_edu_trend.png")


def plot_heatmap_group_scores(df: pd.DataFrame):
    print("\n── Heatmap — group avg scores")
    pivot = df.pivot_table(values="avg_score", index="race_ethnicity",
                           columns="gender", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(7, 5), facecolor=DARK_BG)
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd",
                linewidths=0.5, linecolor="#1A2A3A", ax=ax)
    ax.set_title("Avg Score: Race × Gender", fontsize=13, color=TEXT_CLR)
    plt.tight_layout()
    _save(fig, HEAT, "heatmap_race_gender.png")


def plot_outlier_analysis(df: pd.DataFrame):
    print("\n── Outlier analysis (IQR)")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=DARK_BG)
    fig.suptitle("Outlier Analysis — IQR Method", fontsize=14, color=TEXT_CLR)

    for ax, col, clr in zip(axes, SCORE_COLS, PALETTE):
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
        outliers = df[(df[col] < lo) | (df[col] > hi)]

        ax.scatter(range(len(df)), df[col].sort_values().values,
                   alpha=0.25, s=8, color=clr, label="Normal")
        idx_sorted = df[col].sort_values().reset_index(drop=True)
        out_idx = [i for i, v in enumerate(idx_sorted) if v < lo or v > hi]
        ax.scatter(out_idx, outliers[col].sort_values().values,
                   color="#FF4C4C", s=18, zorder=5, label=f"Outliers ({len(outliers)})")
        ax.axhline(lo, color="#FFD700", lw=1, ls="--")
        ax.axhline(hi, color="#FFD700", lw=1, ls="--", label="IQR Bounds")
        ax.set_title(col.replace("_"," ").title())
        ax.legend(fontsize=8)

    plt.tight_layout()
    _save(fig, BOX, "outlier_analysis.png")


def plot_interactive_plotly(df: pd.DataFrame):
    """Generate and save interactive Plotly charts as HTML."""
    print("\n── Interactive Plotly charts")

    # 1. Scatter matrix
    fig = px.scatter_matrix(df, dimensions=SCORE_COLS, color="gender",
                             color_discrete_map={"male": "#2D6A9F", "female": "#E8A838"},
                             title="Interactive Scatter Matrix", opacity=0.5)
    fig.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG, font_color=TEXT_CLR)
    fig.write_html(os.path.join(DASH, "scatter_matrix.html"))
    print("   💾  Saved → visuals/dashboards/scatter_matrix.html")

    # 2. Box plot by test prep
    fig2 = px.box(df, x="test_preparation_course", y="avg_score", color="gender",
                  color_discrete_map={"male": "#2D6A9F", "female": "#E05C5C"},
                  title="Avg Score by Test Prep & Gender", points="outliers")
    fig2.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG, font_color=TEXT_CLR)
    fig2.write_html(os.path.join(DASH, "boxplot_testprep_gender.html"))
    print("   💾  Saved → visuals/dashboards/boxplot_testprep_gender.html")

    # 3. Sunburst chart
    fig3 = px.sunburst(df, path=["gender","lunch","test_preparation_course","pass_fail"],
                       values="avg_score", title="Score Breakdown Sunburst",
                       color_discrete_sequence=PALETTE)
    fig3.update_layout(paper_bgcolor=DARK_BG, font_color=TEXT_CLR)
    fig3.write_html(os.path.join(DASH, "sunburst.html"))
    print("   💾  Saved → visuals/dashboards/sunburst.html")

    # 4. Bar — avg score by parental edu
    edu_order = ["some high school","high school","some college",
                 "associate's degree","bachelor's degree","master's degree"]
    edu_mean = df.groupby("parental_level_of_education")["avg_score"].mean().reindex(edu_order).reset_index()
    fig4 = px.bar(edu_mean, x="parental_level_of_education", y="avg_score",
                  color="avg_score", color_continuous_scale="Blues",
                  title="Avg Score by Parental Education")
    fig4.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG, font_color=TEXT_CLR)
    fig4.write_html(os.path.join(DASH, "bar_parental_edu.html"))
    print("   💾  Saved → visuals/dashboards/bar_parental_edu.html")


# ══════════════════════════════════════════════════════════════════
# 5. INSIGHTS
# ══════════════════════════════════════════════════════════════════

def generate_insights(df: pd.DataFrame, stats_dict: dict) -> list:
    insights = []

    # Score averages
    for col in SCORE_COLS:
        insights.append(f"The mean {col.replace('_',' ')} is {df[col].mean():.1f} "
                        f"(std={df[col].std():.1f}).")

    # Gender gap
    m_avg = df[df["gender"]=="male"]["avg_score"].mean()
    f_avg = df[df["gender"]=="female"]["avg_score"].mean()
    diff  = abs(m_avg - f_avg)
    winner = "female" if f_avg > m_avg else "male"
    insights.append(f"Female students score {diff:.1f} points higher on average overall, "
                    f"while male students outperform in math by "
                    f"{df[df['gender']=='male']['math_score'].mean() - df[df['gender']=='female']['math_score'].mean():.1f} pts.")

    # Lunch
    std_avg  = df[df["lunch"]=="standard"]["avg_score"].mean()
    red_avg  = df[df["lunch"]=="free/reduced"]["avg_score"].mean()
    insights.append(f"Students with standard lunch score {std_avg - red_avg:.1f} points higher "
                    f"on average than those with free/reduced lunch — a potential socioeconomic signal.")

    # Test prep
    prep_done = df[df["test_preparation_course"]=="completed"]["avg_score"].mean()
    prep_none = df[df["test_preparation_course"]=="none"]["avg_score"].mean()
    insights.append(f"Completing test prep boosts average score by {prep_done - prep_none:.1f} pts "
                    f"({prep_none:.1f} → {prep_done:.1f}).")

    # Parental edu
    top_edu  = df[df["parental_level_of_education"]=="master's degree"]["avg_score"].mean()
    low_edu  = df[df["parental_level_of_education"]=="some high school"]["avg_score"].mean()
    insights.append(f"Students whose parents hold a master's degree average {top_edu:.1f} vs "
                    f"{low_edu:.1f} for 'some high school' — a {top_edu-low_edu:.1f}-pt gap.")

    # Correlation
    r_mw = df["math_score"].corr(df["writing_score"])
    insights.append(f"Math and writing scores are strongly correlated (r={r_mw:.3f}), "
                    f"suggesting a shared academic competency factor.")

    # Pass rate
    pass_pct = (df["pass_fail"]=="Pass").mean()*100
    insights.append(f"Overall pass rate: {pass_pct:.1f}% of students achieve an average ≥ 50.")

    # Grade distribution
    top_pct = (df["grade"].isin(["A","A+"])).mean()*100
    insights.append(f"{top_pct:.1f}% of students achieved an A or A+, "
                    f"while {(df['grade']=='F').mean()*100:.1f}% failed.")

    print("\n" + "═"*60)
    print("  STEP 5 — KEY INSIGHTS")
    print("═"*60)
    for i, ins in enumerate(insights, 1):
        print(f"\n  💡 {i}. {ins}")

    return insights


# ══════════════════════════════════════════════════════════════════
# 6. SUMMARY DASHBOARD IMAGE
# ══════════════════════════════════════════════════════════════════

def plot_summary_dashboard(df: pd.DataFrame):
    """One large summary figure with 6 panels."""
    print("\n── Summary dashboard image")
    fig = plt.figure(figsize=(20, 14), facecolor=DARK_BG)
    fig.suptitle("📊  Student Performance — EDA Summary Dashboard",
                 fontsize=18, color=TEXT_CLR, y=0.98, fontweight="bold")

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.35)

    # 1. Avg score histogram
    ax1 = fig.add_subplot(gs[0, 0])
    sns.histplot(df["avg_score"], kde=True, ax=ax1, color=PALETTE[0], bins=25, edgecolor="none")
    ax1.set_title("Avg Score Distribution"); ax1.set_xlabel("Score")

    # 2. Gender bar
    ax2 = fig.add_subplot(gs[0, 1])
    gen_mean = df.groupby("gender")[SCORE_COLS].mean()
    gen_mean.T.plot(kind="bar", ax=ax2, color=[PALETTE[0], PALETTE[3]], edgecolor="none")
    ax2.set_title("Mean Scores by Gender"); ax2.set_xticklabels([c.replace("_score","").title() for c in SCORE_COLS], rotation=0)
    ax2.legend(title="Gender")

    # 3. Lunch boxplot
    ax3 = fig.add_subplot(gs[0, 2])
    sns.boxplot(data=df, x="lunch", y="avg_score", ax=ax3, palette=PALETTE, linewidth=1)
    ax3.set_title("Avg Score by Lunch Type"); ax3.set_xlabel("")

    # 4. Correlation heatmap (mini)
    ax4 = fig.add_subplot(gs[1, 0])
    corr = df[SCORE_COLS].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax4,
                linewidths=0.4, cbar=False, square=True)
    ax4.set_title("Score Correlations")

    # 5. Test prep impact
    ax5 = fig.add_subplot(gs[1, 1])
    prep_mean = df.groupby("test_preparation_course")["avg_score"].mean()
    ax5.bar(prep_mean.index, prep_mean.values,
            color=[PALETTE[1], PALETTE[2]], edgecolor="none", alpha=0.85)
    for i, v in enumerate(prep_mean.values):
        ax5.text(i, v+0.5, f"{v:.1f}", ha="center", color=TEXT_CLR, fontsize=10)
    ax5.set_title("Avg Score by Test Prep"); ax5.set_xlabel("")

    # 6. Parental edu line
    ax6 = fig.add_subplot(gs[1, 2])
    edu_order = ["some high school","high school","some college",
                 "associate's degree","bachelor's degree","master's degree"]
    edu_labels = ["Some HS","HS","College","Assoc.","Bach.","Master"]
    edu_avg = df.groupby("parental_level_of_education")["avg_score"].mean().reindex(edu_order)
    ax6.plot(edu_labels, edu_avg.values, marker="o", color=PALETTE[4], lw=2, markersize=7)
    ax6.set_title("Avg Score vs Parental Edu"); ax6.set_xticklabels(edu_labels, rotation=20, ha="right", fontsize=8)

    # 7. Grade distribution (full bottom row)
    ax7 = fig.add_subplot(gs[2, :])
    grade_order = ["F","D","C","B","A","A+"]
    grade_counts = df["grade"].value_counts().reindex(grade_order, fill_value=0)
    colors_grade = ["#E05C5C","#E8943A","#E8D83A","#3CB371","#2D6A9F","#9B59B6"]
    bars = ax7.bar(grade_counts.index, grade_counts.values,
                   color=colors_grade, edgecolor="none", alpha=0.9)
    for bar, v in zip(bars, grade_counts.values):
        ax7.text(bar.get_x()+bar.get_width()/2, v+2, str(v),
                 ha="center", va="bottom", color=TEXT_CLR, fontsize=10)
    ax7.set_title("Grade Distribution (F → A+)", fontsize=13)
    ax7.set_xlabel("Grade"); ax7.set_ylabel("Count")

    path = os.path.join(DASH, "summary_dashboard.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"   💾  Saved → visuals/dashboards/summary_dashboard.png")


# ══════════════════════════════════════════════════════════════════
# 7. TEXT REPORT
# ══════════════════════════════════════════════════════════════════

def generate_text_report(df: pd.DataFrame, insights: list):
    """Write a structured markdown report."""
    print("\n── Generating text report")
    lines = [
        "# Student Performance — EDA Report\n",
        f"**Dataset shape:** {df.shape[0]:,} rows × {df.shape[1]} columns\n",
        "\n## Dataset Overview\n",
        "| Column | Dtype | Non-Null | Unique |",
        "|--------|-------|---------|--------|",
    ]
    for col in df.columns:
        lines.append(f"| {col} | {df[col].dtype} | {df[col].notna().sum()} | {df[col].nunique()} |")

    lines += ["\n## Descriptive Statistics\n",
              df[SCORE_COLS + ["avg_score"]].describe().to_markdown(),
              "\n## Correlation Matrix\n",
              df[SCORE_COLS].corr().to_markdown(),
              "\n## Key Insights\n"]
    for i, ins in enumerate(insights, 1):
        lines.append(f"{i}. {ins}\n")

    lines += ["\n## Grade Distribution\n",
              df["grade"].value_counts().sort_index().to_markdown(),
              "\n## Pass/Fail\n",
              df["pass_fail"].value_counts().to_markdown(),
              "\n---\n*Report generated by EDA Project — Student Performance Analysis*\n"]

    report_path = os.path.join(REPORT, "final_report.md")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"   💾  Saved → reports/final_report.md")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def run_full_eda():
    print("\n" + "█"*60)
    print("  🎓  STUDENT PERFORMANCE — END-TO-END EDA")
    print("█"*60)

    # 1. Load
    raw_df = load_and_inspect(os.path.join(DATA, "raw_data.csv"))

    # 2. Clean
    df = clean_data(raw_df)

    # 3. Stats
    stats_dict = statistical_analysis(df)

    # 4. Visualisations
    print("\n" + "═"*60)
    print("  STEP 4 — GENERATING VISUALISATIONS")
    print("═"*60)
    plot_missing_values(raw_df)
    plot_score_distributions(df)
    plot_avg_score_histogram(df)
    plot_countplots(df)
    plot_race_distribution(df)
    plot_grade_distribution(df)
    plot_boxplots(df)
    plot_correlation_heatmap(df)
    plot_pairplot(df)
    plot_scatterplots(df)
    plot_parental_edu_impact(df)
    plot_line_charts(df)
    plot_heatmap_group_scores(df)
    plot_outlier_analysis(df)
    plot_interactive_plotly(df)
    plot_summary_dashboard(df)

    # 5. Insights
    insights = generate_insights(df, stats_dict)

    # 6. Report
    print("\n" + "═"*60)
    print("  STEP 6 — GENERATING REPORT")
    print("═"*60)
    generate_text_report(df, insights)

    print("\n" + "█"*60)
    print("  ✅  EDA COMPLETE — All outputs saved")
    print("█"*60 + "\n")
    return df, insights


if __name__ == "__main__":
    run_full_eda()
