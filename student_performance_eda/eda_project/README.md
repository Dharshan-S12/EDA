# 📊 Student Performance — End-to-End Exploratory Data Analysis

> A professional, portfolio-ready EDA project analysing what factors influence student academic performance — built with Python, Seaborn, Plotly, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![Pandas](https://img.shields.io/badge/pandas-1.5%2B-150458?logo=pandas)
![Streamlit](https://img.shields.io/badge/Streamlit-1.20%2B-FF4B4B?logo=streamlit)
![Plotly](https://img.shields.io/badge/Plotly-5.11%2B-3F4F75?logo=plotly)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

This project performs a comprehensive **Exploratory Data Analysis** on a 1,000-student academic performance dataset. It answers questions like:

- Does test preparation make a measurable difference?
- How much does parental education level matter?
- Is there a gender gap in scores — and in which subjects?
- Does lunch type (a socioeconomic proxy) influence performance?

The project is structured as a **production-style analytics pipeline** with:
- Automated data cleaning and feature engineering
- 15+ professional visualisations (static + interactive)
- Statistical tests (Shapiro-Wilk, t-test, correlation)
- An interactive **Streamlit dashboard**
- A structured **Markdown report**

---

## 📁 Project Structure

```
eda_project/
│
├── dataset/
│   ├── raw_data.csv          ← Original data (with missing values & duplicates)
│   └── cleaned_data.csv      ← Cleaned + feature-engineered data
│
├── visuals/
│   ├── histograms/           ← Score distributions, grade/pass-fail charts
│   ├── heatmaps/             ← Correlation heatmaps
│   ├── scatterplots/         ← Pairplots, scatter triptych, line charts
│   ├── boxplots/             ← Boxplots, violin plots, outlier analysis
│   └── dashboards/           ← Interactive HTML charts + summary image
│
├── reports/
│   └── final_report.md       ← Structured EDA report
│
├── eda_analysis.py           ← Full EDA pipeline script
├── app.py                    ← Interactive Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## 🗃️ Dataset Details

| Feature | Type | Description |
|---|---|---|
| `gender` | Categorical | male / female |
| `race_ethnicity` | Categorical | Groups A–E |
| `parental_level_of_education` | Categorical | 6 levels from "some high school" to "master's degree" |
| `lunch` | Categorical | standard / free-reduced (socioeconomic proxy) |
| `test_preparation_course` | Categorical | completed / none |
| `math_score` | Numeric | 0–100 |
| `reading_score` | Numeric | 0–100 |
| `writing_score` | Numeric | 0–100 |

**Engineered Features:** `avg_score`, `total_score`, `pass_fail`, `grade`, `parental_edu_rank`

---

## 🛠️ Technologies Used

| Library | Purpose |
|---|---|
| `pandas` | Data loading, cleaning, feature engineering |
| `numpy` | Numerical operations |
| `matplotlib` | Base static visualisations |
| `seaborn` | Statistical plots (heatmaps, violin, pairplot) |
| `plotly` | Interactive charts (scatter matrix, sunburst, box) |
| `scipy` | Statistical tests (t-test, Shapiro-Wilk) |
| `missingno` | Missing value matrix visualisation |
| `streamlit` | Interactive web dashboard |

---

## ⚙️ Installation Guide

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/student-performance-eda.git
cd student-performance-eda
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate          # macOS/Linux
venv\Scripts\activate             # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Run the full EDA pipeline
```bash
python eda_analysis.py
```
This will:
- Load and inspect `dataset/raw_data.csv`
- Clean the data and save `dataset/cleaned_data.csv`
- Perform statistical analysis
- Generate 15+ visualisations in the `visuals/` folder
- Create `reports/final_report.md`

### Launch the interactive dashboard
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📊 EDA Workflow

```
Raw Data → Inspection → Cleaning → Statistical Analysis
    → Visualisations → Insights → Report
```

1. **Data Inspection** — shape, dtypes, missing values, duplicates
2. **Data Cleaning** — remove duplicates, fill missing values with median, clip outliers, add derived columns
3. **Statistical Analysis** — descriptive stats, normality test, t-test, correlation
4. **Visualisations** — 15+ charts across histograms, boxplots, heatmaps, scatterplots
5. **Insights** — 8 data-driven findings
6. **Report** — `reports/final_report.md`

---

## 💡 Key Findings & Insights

| # | Insight |
|---|---|
| 1 | Female students score ~2.8 pts higher on average; males lead in math by ~3.5 pts |
| 2 | Standard lunch students outperform free/reduced by ~7.8 pts (socioeconomic signal) |
| 3 | Completing test prep boosts average score by **10 pts** |
| 4 | Students with master's-degree parents score 13 pts higher than "some high school" |
| 5 | Reading & writing scores are strongly correlated (r ≈ 0.38) |
| 6 | All score distributions pass normality tests (Shapiro-Wilk p > 0.05) |
| 7 | Overall pass rate is ~99.2% (average ≥ 50) |
| 8 | Gender gap in math is statistically significant (t-test p < 0.001) |

---

## 🖼️ Sample Visualisations

- `visuals/dashboards/summary_dashboard.png` — Overview dashboard
- `visuals/histograms/score_distributions.png` — Score histograms with KDE
- `visuals/heatmaps/correlation_heatmap.png` — Feature correlation matrix
- `visuals/boxplots/boxplot_gender.png` — Score spread by gender
- `visuals/scatterplots/pairplot.png` — Pairwise score relationships
- `visuals/dashboards/sunburst.html` — Interactive hierarchical breakdown

---

## 🔮 Future Improvements

- [ ] Machine learning model to predict student grade category
- [ ] Automated PDF report generation with charts embedded
- [ ] Sweetviz / ydata-profiling automated EDA report
- [ ] Deploy dashboard to Streamlit Cloud
- [ ] Add real-world dataset (Kaggle Student Performance)
- [ ] Time-series simulation for academic progress tracking
- [ ] Bias analysis across race/ethnicity groups

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Built as a professional portfolio project for Data Analyst / Data Science roles.*
