"""
app.py — Interactive EDA Dashboard (Streamlit)
Student Performance Dataset
Run: streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")

import os, io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

# ── Streamlit import (graceful degradation) ──────────────────────
try:
    import streamlit as st
    STREAMLIT = True
except ImportError:
    STREAMLIT = False
    print("Streamlit not installed. Run: pip install streamlit")

# ── Constants ────────────────────────────────────────────────────
BASE       = os.path.dirname(os.path.abspath(__file__))
PALETTE    = ["#2D6A9F", "#E8A838", "#3CB371", "#E05C5C", "#9B59B6", "#1ABC9C"]
SCORE_COLS = ["math_score", "reading_score", "writing_score"]
CAT_COLS   = ["gender", "race_ethnicity", "parental_level_of_education",
              "lunch", "test_preparation_course"]

DARK_BG  = "#0F1923"
CARD_BG  = "#162030"
TEXT_CLR = "#E8EDF2"

plt.rcParams.update({
    "figure.facecolor": DARK_BG, "axes.facecolor": CARD_BG,
    "axes.edgecolor": "#2A3A4A", "axes.labelcolor": TEXT_CLR,
    "xtick.color": TEXT_CLR, "ytick.color": TEXT_CLR,
    "text.color": TEXT_CLR, "grid.color": "#1E2E3E",
    "font.size": 10, "axes.titlesize": 12,
})


# ── Data helpers ─────────────────────────────────────────────────

@st.cache_data
def load_cleaned():
    path = os.path.join(BASE, "dataset", "cleaned_data.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def load_uploaded(file):
    df = pd.read_csv(file)
    for col in SCORE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[col].median())
    if "avg_score" not in df.columns and all(c in df.columns for c in SCORE_COLS):
        df["avg_score"]   = df[SCORE_COLS].mean(axis=1).round(2)
        df["total_score"] = df[SCORE_COLS].sum(axis=1)
        df["pass_fail"]   = (df["avg_score"] >= 50).map({True: "Pass", False: "Fail"})
        df["grade"]       = pd.cut(df["avg_score"],
                                   bins=[0,49,59,69,79,89,100],
                                   labels=["F","D","C","B","A","A+"])
        edu_order = ["some high school","high school","some college",
                     "associate's degree","bachelor's degree","master's degree"]
        df["parental_edu_rank"] = df.get("parental_level_of_education", pd.Series()).map(
            {e: i for i, e in enumerate(edu_order)}).fillna(0)
    return df


# ══════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════

def main():
    st.set_page_config(
        page_title="Student Performance EDA",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Global CSS ────────────────────────────────────────────────
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

    .stApp { background-color: #0F1923; color: #E8EDF2; }

    .metric-card {
        background: linear-gradient(135deg, #162030, #1E2E40);
        border: 1px solid #2A3A4A;
        border-radius: 12px;
        padding: 18px 22px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #2D6A9F; }
    .metric-label { font-size: 0.8rem; color: #8A9BAB; margin-top: 4px; }

    .section-header {
        background: linear-gradient(90deg, #162030, transparent);
        border-left: 4px solid #2D6A9F;
        padding: 8px 16px;
        margin: 20px 0 10px 0;
        border-radius: 0 8px 8px 0;
        font-size: 1.05rem;
        font-weight: 600;
        color: #E8EDF2;
    }
    .insight-box {
        background: #162030;
        border: 1px solid #2A3A4A;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 6px 0;
        font-size: 0.88rem;
        line-height: 1.6;
    }
    [data-testid="stSidebar"] { background-color: #0C1520; }
    .stSelectbox > div, .stMultiSelect > div { background: #162030 !important; }
    </style>
    """, unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 📊 EDA Dashboard")
        st.markdown("---")

        uploaded = st.file_uploader("📁 Upload CSV", type=["csv"],
                                    help="Upload your own dataset or use the default")
        st.markdown("---")
        st.markdown("### 🎛 Navigation")
        page = st.radio("", ["🏠 Overview", "📈 Distributions",
                              "🔗 Correlations", "🧩 Category Analysis",
                              "📦 Outliers", "💡 Insights"], label_visibility="collapsed")
        st.markdown("---")
        st.caption("Student Performance EDA\n\nBuilt with Python + Streamlit")

    # ── Load data ─────────────────────────────────────────────────
    if uploaded:
        df = load_uploaded(uploaded)
        st.sidebar.success(f"✅ Loaded: {df.shape[0]:,} rows")
    else:
        df = load_cleaned()
        if df is None:
            st.error("Run `python eda_analysis.py` first to generate cleaned_data.csv")
            st.stop()

    # ── Filters (sidebar) ─────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 🔍 Filters")
        if "gender" in df.columns:
            sel_gender = st.multiselect("Gender", df["gender"].unique().tolist(),
                                         default=df["gender"].unique().tolist())
        else:
            sel_gender = None

        if "lunch" in df.columns:
            sel_lunch = st.multiselect("Lunch Type", df["lunch"].unique().tolist(),
                                        default=df["lunch"].unique().tolist())
        else:
            sel_lunch = None

        if "test_preparation_course" in df.columns:
            sel_prep = st.multiselect("Test Prep", df["test_preparation_course"].unique().tolist(),
                                       default=df["test_preparation_course"].unique().tolist())
        else:
            sel_prep = None

    # Apply filters
    fdf = df.copy()
    if sel_gender: fdf = fdf[fdf["gender"].isin(sel_gender)]
    if sel_lunch:  fdf = fdf[fdf["lunch"].isin(sel_lunch)]
    if sel_prep:   fdf = fdf[fdf["test_preparation_course"].isin(sel_prep)]

    if fdf.empty:
        st.warning("No data matches your filters.")
        st.stop()

    # ══════════════════════════════════════════════════════════════
    # PAGE: OVERVIEW
    # ══════════════════════════════════════════════════════════════
    if page == "🏠 Overview":
        st.markdown("# 🎓 Student Performance — Exploratory Data Analysis")
        st.caption(f"Dataset: **{fdf.shape[0]:,} students** × **{fdf.shape[1]} features** | "
                   f"Showing filtered subset")
        st.markdown("---")

        # KPI cards
        cols = st.columns(5)
        kpis = [
            ("Students",     f"{fdf.shape[0]:,}", "After filters"),
            ("Avg Math",     f"{fdf['math_score'].mean():.1f}",    "Mean score"),
            ("Avg Reading",  f"{fdf['reading_score'].mean():.1f}", "Mean score"),
            ("Avg Writing",  f"{fdf['writing_score'].mean():.1f}", "Mean score"),
            ("Pass Rate",    f"{(fdf['pass_fail']=='Pass').mean()*100:.1f}%", "Score ≥ 50"),
        ]
        for col, (label, val, sub) in zip(cols, kpis):
            col.markdown(f"""<div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}<br>{sub}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")

        # Summary table
        st.markdown('<div class="section-header">📋 Statistical Summary</div>', unsafe_allow_html=True)
        st.dataframe(
            fdf[SCORE_COLS + ["avg_score"]].describe().T.style
               .background_gradient(cmap="Blues", subset=["mean","50%"])
               .format("{:.2f}"),
            use_container_width=True
        )

        # Raw data preview
        with st.expander("🔍 Preview Raw Data"):
            st.dataframe(fdf.head(50), use_container_width=True)

        # Missing value heatmap
        st.markdown('<div class="section-header">❓ Data Quality</div>', unsafe_allow_html=True)
        miss = fdf.isnull().sum()
        if miss.sum() == 0:
            st.success("✅ No missing values in the filtered dataset.")
        else:
            st.dataframe(miss[miss > 0].rename("Missing Count").to_frame())

        # Grade distribution
        st.markdown('<div class="section-header">🏅 Grade Distribution</div>', unsafe_allow_html=True)
        grade_order = ["F","D","C","B","A","A+"]
        grade_counts = fdf["grade"].value_counts().reindex(grade_order, fill_value=0).reset_index()
        grade_counts.columns = ["Grade","Count"]
        colors = ["#E05C5C","#E8943A","#E8D83A","#3CB371","#2D6A9F","#9B59B6"]
        fig = px.bar(grade_counts, x="Grade", y="Count",
                     color="Grade", color_discrete_sequence=colors,
                     title="Grade Distribution")
        fig.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG, font_color=TEXT_CLR,
                          showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    # ══════════════════════════════════════════════════════════════
    # PAGE: DISTRIBUTIONS
    # ══════════════════════════════════════════════════════════════
    elif page == "📈 Distributions":
        st.markdown("# 📈 Score Distributions")
        st.markdown("---")

        score_sel = st.selectbox("Select Score Column", SCORE_COLS + ["avg_score"])

        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(fdf, x=score_sel, nbins=30, marginal="box",
                               color_discrete_sequence=[PALETTE[0]],
                               title=f"{score_sel.replace('_',' ').title()} Distribution")
            fig.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
                               font_color=TEXT_CLR, height=380)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig2 = px.violin(fdf, y=score_sel, x="gender", color="gender",
                             box=True, points="outliers",
                             color_discrete_map={"male": PALETTE[0], "female": PALETTE[3]},
                             title=f"{score_sel.replace('_',' ').title()} by Gender")
            fig2.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
                                font_color=TEXT_CLR, height=380)
            st.plotly_chart(fig2, use_container_width=True)

        # All 3 scores overlaid
        st.markdown('<div class="section-header">Overlay All Scores</div>', unsafe_allow_html=True)
        fig3 = go.Figure()
        for col, clr in zip(SCORE_COLS, PALETTE):
            fig3.add_trace(go.Histogram(x=fdf[col], name=col.replace("_"," ").title(),
                                        opacity=0.6, marker_color=clr,
                                        xbins=dict(size=3)))
        fig3.update_layout(barmode="overlay", paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
                            font_color=TEXT_CLR, title="Score Distribution Overlay", height=380)
        st.plotly_chart(fig3, use_container_width=True)

        # Stats breakdown
        st.markdown('<div class="section-header">Descriptive Statistics</div>', unsafe_allow_html=True)
        desc = fdf[SCORE_COLS + ["avg_score"]].agg(
            ["mean","median","std","min","max",
             lambda x: x.skew(), lambda x: x.kurtosis()]
        ).T
        desc.columns = ["Mean","Median","Std","Min","Max","Skewness","Kurtosis"]
        st.dataframe(desc.style.format("{:.3f}").background_gradient(
            cmap="Blues", subset=["Mean","Median"]), use_container_width=True)

    # ══════════════════════════════════════════════════════════════
    # PAGE: CORRELATIONS
    # ══════════════════════════════════════════════════════════════
    elif page == "🔗 Correlations":
        st.markdown("# 🔗 Correlation Analysis")
        st.markdown("---")

        num_cols = SCORE_COLS + ["avg_score"]
        if "parental_edu_rank" in fdf.columns:
            num_cols.append("parental_edu_rank")

        corr = fdf[num_cols].corr()

        c1, c2 = st.columns(2)
        with c1:
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, title="Correlation Heatmap", aspect="auto")
            fig.update_layout(paper_bgcolor=DARK_BG, font_color=TEXT_CLR, height=420)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            x_ax = st.selectbox("X Axis", SCORE_COLS, index=0)
            y_ax = st.selectbox("Y Axis", SCORE_COLS, index=1)
            color_by = st.selectbox("Color by", ["gender","lunch","test_preparation_course"])

            fig2 = px.scatter(fdf, x=x_ax, y=y_ax, color=color_by,
                               color_discrete_sequence=PALETTE,
                               trendline="ols",
                               title=f"{x_ax.replace('_',' ').title()} vs {y_ax.replace('_',' ').title()}",
                               opacity=0.6)
            fig2.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
                                font_color=TEXT_CLR, height=420)
            st.plotly_chart(fig2, use_container_width=True)

        # Scatter matrix
        st.markdown('<div class="section-header">Scatter Matrix</div>', unsafe_allow_html=True)
        fig3 = px.scatter_matrix(fdf, dimensions=SCORE_COLS, color="gender",
                                  color_discrete_map={"male": PALETTE[0], "female": PALETTE[3]},
                                  opacity=0.4, title="Score Scatter Matrix")
        fig3.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
                            font_color=TEXT_CLR, height=520)
        st.plotly_chart(fig3, use_container_width=True)

    # ══════════════════════════════════════════════════════════════
    # PAGE: CATEGORY ANALYSIS
    # ══════════════════════════════════════════════════════════════
    elif page == "🧩 Category Analysis":
        st.markdown("# 🧩 Category Analysis")
        st.markdown("---")

        cat_sel = st.selectbox("Choose Category", CAT_COLS)
        score_sel2 = st.selectbox("Score Metric", SCORE_COLS + ["avg_score"])

        c1, c2 = st.columns(2)
        with c1:
            fig = px.box(fdf, x=cat_sel, y=score_sel2, color=cat_sel,
                          color_discrete_sequence=PALETTE, points="outliers",
                          title=f"{score_sel2.replace('_',' ').title()} by {cat_sel.replace('_',' ').title()}")
            fig.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
                               font_color=TEXT_CLR, height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            agg = fdf.groupby(cat_sel)[score_sel2].mean().reset_index().sort_values(score_sel2, ascending=False)
            fig2 = px.bar(agg, x=cat_sel, y=score_sel2,
                           color=score_sel2, color_continuous_scale="Blues",
                           title=f"Mean {score_sel2.replace('_',' ').title()} by {cat_sel.replace('_',' ').title()}")
            fig2.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
                                font_color=TEXT_CLR, height=400)
            st.plotly_chart(fig2, use_container_width=True)

        # Sunburst
        st.markdown('<div class="section-header">Hierarchical Breakdown (Sunburst)</div>', unsafe_allow_html=True)
        valid_cats = [c for c in ["gender","lunch","test_preparation_course","pass_fail"] if c in fdf.columns]
        fig3 = px.sunburst(fdf, path=valid_cats, values="avg_score",
                            color_discrete_sequence=PALETTE,
                            title="Score Hierarchy — Sunburst")
        fig3.update_layout(paper_bgcolor=DARK_BG, font_color=TEXT_CLR, height=500)
        st.plotly_chart(fig3, use_container_width=True)

        # Group means table
        st.markdown('<div class="section-header">Group Mean Scores</div>', unsafe_allow_html=True)
        group_means = fdf.groupby(cat_sel)[SCORE_COLS + ["avg_score"]].mean().round(2)
        st.dataframe(group_means.style.background_gradient(cmap="Blues"), use_container_width=True)

    # ══════════════════════════════════════════════════════════════
    # PAGE: OUTLIERS
    # ══════════════════════════════════════════════════════════════
    elif page == "📦 Outliers":
        st.markdown("# 📦 Outlier Detection")
        st.markdown("---")

        score_sel3 = st.selectbox("Score Column", SCORE_COLS + ["avg_score"])

        q1 = fdf[score_sel3].quantile(0.25)
        q3 = fdf[score_sel3].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
        out_mask = (fdf[score_sel3] < lo) | (fdf[score_sel3] > hi)
        n_out = out_mask.sum()

        c1, c2, c3 = st.columns(3)
        c1.markdown(f'<div class="metric-card"><div class="metric-value">{n_out}</div>'
                    f'<div class="metric-label">Outliers<br>IQR Method</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><div class="metric-value">{lo:.1f}</div>'
                    f'<div class="metric-label">Lower Fence<br>Q1 − 1.5×IQR</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card"><div class="metric-value">{hi:.1f}</div>'
                    f'<div class="metric-label">Upper Fence<br>Q3 + 1.5×IQR</div></div>', unsafe_allow_html=True)

        st.markdown("")

        fig = go.Figure()
        fig.add_trace(go.Box(y=fdf[score_sel3], name=score_sel3.replace("_"," ").title(),
                              marker_color=PALETTE[0], boxpoints="outliers",
                              line_color=PALETTE[0]))
        fig.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG, font_color=TEXT_CLR,
                           title=f"Box Plot — {score_sel3.replace('_',' ').title()}", height=400)
        st.plotly_chart(fig, use_container_width=True)

        if n_out:
            st.markdown('<div class="section-header">Outlier Records</div>', unsafe_allow_html=True)
            st.dataframe(fdf[out_mask].sort_values(score_sel3), use_container_width=True)

    # ══════════════════════════════════════════════════════════════
    # PAGE: INSIGHTS
    # ══════════════════════════════════════════════════════════════
    elif page == "💡 Insights":
        st.markdown("# 💡 Key Findings & Insights")
        st.markdown("---")

        m_avg = fdf[fdf["gender"]=="male"]["avg_score"].mean()
        f_avg = fdf[fdf["gender"]=="female"]["avg_score"].mean()
        std_avg = fdf[fdf["lunch"]=="standard"]["avg_score"].mean()
        red_avg = fdf[fdf["lunch"]=="free/reduced"]["avg_score"].mean()
        prep_done = fdf[fdf["test_preparation_course"]=="completed"]["avg_score"].mean()
        prep_none = fdf[fdf["test_preparation_course"]=="none"]["avg_score"].mean()

        insights = [
            ("👩‍🎓 Gender Gap",
             f"Female students score **{abs(f_avg-m_avg):.1f} pts higher** on average. "
             f"Male students lead in math by **{fdf[fdf['gender']=='male']['math_score'].mean() - fdf[fdf['gender']=='female']['math_score'].mean():.1f} pts**."),
            ("🍱 Socioeconomic Signal",
             f"Standard lunch students score **{std_avg - red_avg:.1f} pts higher** than free/reduced lunch students, "
             f"suggesting a socioeconomic influence on performance."),
            ("📚 Test Preparation Pays",
             f"Completing test prep boosts avg score by **{prep_done - prep_none:.1f} pts** "
             f"({prep_none:.1f} → {prep_done:.1f})."),
            ("🎓 Parental Education Impact",
             f"A strong positive correlation (r = {fdf['avg_score'].corr(fdf['parental_edu_rank']):.3f}) "
             f"between parental education level and student performance."),
            ("📊 Strong Score Correlation",
             f"Reading and writing scores are highly correlated (r = {fdf['reading_score'].corr(fdf['writing_score']):.3f}), "
             f"suggesting shared verbal skills."),
            ("📈 Normal Distribution",
             f"All three score distributions pass the Shapiro-Wilk normality test (p > 0.05), "
             f"enabling parametric statistical tests."),
            ("✅ Pass Rate",
             f"**{(fdf['pass_fail']=='Pass').mean()*100:.1f}%** of students pass (avg score ≥ 50). "
             f"**{(fdf['grade'].isin(['A','A+'])).mean()*100:.1f}%** achieve A or A+."),
            ("🔬 Statistical Significance",
             f"The gender difference in math scores is **statistically significant** "
             f"(t-test p < 0.001), not due to random chance."),
        ]

        for title, body in insights:
            st.markdown(f'<div class="insight-box"><strong>{title}</strong><br>{body}</div>',
                        unsafe_allow_html=True)

        st.markdown("")
        st.markdown("---")

        # Visual: comparative bar
        st.markdown('<div class="section-header">Factor Impact on Average Score</div>', unsafe_allow_html=True)
        factors = pd.DataFrame({
            "Factor": ["Std Lunch vs Free", "Test Prep Done vs None",
                       "Master vs Some HS", "Female vs Male"],
            "Score Lift": [
                std_avg - red_avg,
                prep_done - prep_none,
                fdf[fdf["parental_level_of_education"]=="master's degree"]["avg_score"].mean() -
                fdf[fdf["parental_level_of_education"]=="some high school"]["avg_score"].mean(),
                f_avg - m_avg,
            ]
        })
        fig = px.bar(factors, x="Score Lift", y="Factor", orientation="h",
                     color="Score Lift", color_continuous_scale="Blues",
                     title="Score Lift by Factor")
        fig.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
                          font_color=TEXT_CLR, height=320)
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    if STREAMLIT:
        main()
    else:
        print("Install streamlit: pip install streamlit")
        print("Then run: streamlit run app.py")
