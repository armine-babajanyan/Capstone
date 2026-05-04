---
geometry: margin=0.75in
fontsize: 10pt
header-includes:
  - \usepackage{booktabs}
  - \usepackage{longtable}
  - \usepackage{array}
  - \usepackage{calc}
  - \AtBeginEnvironment{longtable}{\footnotesize}
---


# Capstone Project: Predicting Bank Financial Deterioration and Growth

**Author:** Armine Babajanyan  
**Date:** May 2, 2026

---

## 1. Project Overview

This project builds a dual-target machine learning pipeline to **predict financial deterioration** (crisis) and **rapid expansion** (growth) in U.S. commercial banks one year ahead. Using quarterly FDIC Call Report data from 1978 to 2024, the pipeline integrates traditional statistical panel models with state-of-the-art gradient boosting ensembles to provide a comprehensive early-warning system for regulators and researchers.

The core objective is to determine whether the drivers of bank failure are symmetric to the drivers of success, or if unique risk factors exist for each tail of the performance distribution.

---

## 2. Data Sources

The analysis relies on a high-dimensional dataset merged from multiple regulatory and macroeconomic sources:

| Source | File | Description |
|--------|------|-------------|
| FDIC Call Reports | `call-reports-balance-sheets-Jan2026.dta` | Quarterly balance-sheet data (Assets, Liabilities, Equity) |
| FDIC Call Reports | `call-reports-income-statements-Jan2026.dta` | Quarterly income-statement data (Net Income, NIM, ROA) |
| FDIC | `EDOOrders.csv` | Enforcement & Disciplinary Orders |
| OCC | `occ_old.xlsx`, `occ_new.csv` | Historical and recent OCC enforcement actions |
| FDIC | `failures.csv` | Official bank failure list |
| World Bank | `macrodata.csv` | U.S. macroeconomic indicators (GDP, Inflation, Unemployment) |
| FRED | `interest_rates.csv` | Monthly Federal Funds effective rate |

---

## 3. Data Preprocessing Pipeline

The pipeline is implemented in sequential stages to ensure reproducibility and data integrity.

### 3.1 Data Cleaning & Annualization (`01_data_exploration.Rmd` & `02_data_cleaning.Rmd`)
- **Merging**: Merged balance sheet and income statement files on `(id_rssd, date)`.
- **Filtering**: Restricted to U.S. banks (`cntry_nm == "UNITED STATES"`).
- **Pruning**: Removed ~120 redundant columns (e.g., granular deposit breakdowns).
- **Intra-year Dynamics**: Engineered features capturing within-year volatility (standard deviation and max declines in assets/equity across the 4 quarters).
- **Annualization**: Collapsed the quarterly panel to annual (Q4) snapshots, keeping the largest asset record per bank-year.
- **Outlier Treatment**: Winsorized assets and capped implausible ratios (e.g., ROA > 100%).

### 3.2 Target Variable Construction (`03_data_preparation.Rmd`)
Two primary binary targets were constructed with a **one-year lead**:

1.  **`crisis`**: Set to 1 if the bank fails, receives an enforcement order (FDIC/OCC), posts a net loss, or becomes critically undercapitalized (Equity/Assets < 2%) in the following year.
2.  **`growth`**: Set to 1 if the bank's net income grows by $\geq 25\%$ in the following year.

### 3.3 Feature Engineering
The final dataset contains **60 features** categorized into:
- **Balance-sheet levels** (Assets, Equity, Loans, Deposits, Cash, Securities).
- **Financial Ratios** (ROA, ROE, NIM, Capital Ratio, Cost of Funding, NPL Ratio).
- **Growth Rates** (YoY % change in assets, loans, deposits).
- **Volatility** (3-year rolling standard deviation of ROA, Equity, and Assets).
- **Portfolio Composition** (Proportion of Real Estate, C&I, and Agricultural loans).
- **Macroeconomic Controls** (GDP growth, Inflation, Unemployment, Fed Funds rate).

---

## 4. Feature Justification Layer (`04_feature_target_eda.Rmd`)

Before modeling, we performed a statistical discrimination analysis to prove each feature carries signal.

### 4.1 Statistical Discrimination (Cohen's d)
We quantified the difference in distributions between Crisis and Non-crisis banks.
- **Large Effects (|d| > 0.8)**: `roa` (Earnings), `equity_max_decline` (Capital Stress), `capital_ratio` (Solvency).
- **Key Finding**: Crisis banks have significantly lower ROA, higher volatility in equity, and a higher reliance on **time deposits** (CDs) rather than demand deposits, indicating higher funding fragility.

### 4.2 Portfolio Composition Differences
- **Loan Mix**: Crisis-prone banks show a statistically significant over-concentration in **Real Estate loans** and a deficit in **Agricultural lending** compared to the healthy baseline.
- **Funding Mix**: Crisis banks rely 15% more on high-cost time deposits, making them more vulnerable to interest rate shocks.

---

## 5. Modeling Framework

We compare three families of models to capture different aspects of the data.

### 5.1 Panel Statistical Models
To account for the longitudinal nature of bank observations:
- **Logistic Regression & LASSO**: Linear baselines with VIF-based feature selection.
- **Discrete-Time Hazard (Shumway)**: Models the probability of failure as a function of "age" and financial health.
- **Mixed Effects (Mundlak)**: Separates "within-bank" and "between-bank" effects to handle unobserved heterogeneity.
- **GEE (Generalized Estimating Equations)**: Accounts for temporal correlation within banks using an exchangeable correlation structure.

### 5.2 Machine Learning Ensembles
To capture non-linear relationships and interactions:
- **XGBoost & LightGBM**: Gradient boosting trees tuned via **Optuna** (100 trials) maximizing PR-AUC.
- **Random Forest**: Bagging ensemble for robust classification.

### 5.3 Splitting Strategy
- **Temporal Split**: Train (1978–2012), Validation (2014–2017), Test (2019–2023).
- **Gaps**: One-year gaps between windows ensure no information from the future (targets) leaks into the past (features).

---

## 6. Results Summary (Held-out Test Set: 2019–2023)

Performance on the final held-out window for both targets:

### 6.1 Crisis Prediction (Financial Deterioration)

| Model | PR-AUC | ROC-AUC | Recall | Precision | G-mean |
|-------|--------|---------|--------|-----------|--------|
| **LightGBM** | **0.199** | 0.784 | 0.418 | 0.113 | 0.631 |
| XGBoost | 0.188 | 0.787 | 0.506 | 0.085 | 0.683 |
| Random Forest | 0.169 | **0.796** | 0.424 | 0.120 | 0.637 |
| Hazard Model | 0.032 | 0.658 | 0.412 | 0.058 | 0.610 |
| Logit (Baseline)| 0.065 | 0.732 | 0.597 | 0.035 | 0.675 |

### 6.2 Growth Prediction (Rapid Expansion)

| Model | PR-AUC | ROC-AUC | Recall | Precision | G-mean |
|-------|--------|---------|--------|-----------|--------|
| **LightGBM** | **0.294** | **0.726** | 0.264 | 0.347 | 0.496 |
| XGBoost | 0.290 | 0.712 | 0.313 | 0.335 | 0.534 |
| GEE (Indep.) | 0.189 | 0.649 | 0.858 | 0.148 | 0.513 |

---

## 7. Interpretability & Symmetry Analysis

### 7.1 Driver Symmetry (Spearman Rank Correlation)
We tested if the drivers of failure are the mirror image of the drivers of growth.
- **Symmetric Drivers (rho > 0.8)**: `roa`, `capital_ratio`, `cost_of_funding`. These act linearly: high profitability predicts growth, while low profitability predicts crisis.
- **Asymmetric Drivers (rho < 0.3)**: `asset_growth` and `securities`. Extreme asset growth is a **U-shaped risk**: it strongly predicts *both* rapid growth and future failure, indicating that "aggressive expansion" is a double-edged sword.

### 7.2 Consensus SHAP Ranking
Across all models, the top 5 most important features for predicting distress are:
1.  **ROA**: Earnings are the primary early-warning signal.
2.  **Securities**: Proxy for liquidity and interest-rate risk.
3.  **Cost of Funding**: Elevated interest expenses signal perceived market risk.
4.  **Equity Max Decline**: Historical capital instability.
5.  **Unemployment**: Systemic macroeconomic stress.

---

## 8. Robustness Testing

1.  **Time Stability**: PR-AUC remains consistent across 2019–2023, confirming the model generalizes through the COVID-19 period.
2.  **Size Subgroups**: The model is most accurate for mid-sized banks. Large banks ("Too Big to Fail") exhibit more idiosyncratic risk factors that are harder to capture via standard ratios.
3.  **Feature Ablation**: Removing the "Profitability" group leads to a 35% relative drop in PR-AUC, highlighting its critical importance.

---

## 9. Comprehensive Pipeline Structure

The full codebase consists of 19 integrated scripts:

| Order | Script | Function |
|-------|--------|----------|
| 01-03 | `01_exploration` - `03_preparation` | Data cleaning and feature engineering |
| 04 | `04_feature_target_eda.Rmd` | **Justification layer** (Cohen's d, pie charts) |
| 05 | `05_splits.py` | Temporal split logic |
| 06-09 | `06_baselines` - `09_gee` | **Statistical models** (Logit, Hazard, GEE, Mundlak) |
| 10-12 | `10_xgboost` - `12_rf` | **ML models** (XGB, LGBM, RF) |
| 13-14 | `13_calibration`, `14_evaluation` | Testing and probability refinement |
| 15-16 | `15_shap`, `16_symmetry` | Interpretability and driver comparison |
| 17 | `17_robustness` | Stability and subgroup testing |
| 18-19 | `18_global`, `19_mirror_chart` | Final visualization for the paper |

---
