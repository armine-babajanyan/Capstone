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


# Capstone Progress Report — Predicting Bank Financial Deterioration

**Author:** Armine Babajanyan  
**Date:** April 17, 2026

---

## 1. Project Overview

This project builds a machine learning pipeline to **predict financial deterioration in U.S. commercial banks** one year ahead, using quarterly FDIC Call Report data. The pipeline spans data ingestion, cleaning, feature engineering, model training, calibration, evaluation, interpretability analysis, and robustness testing.

---

## 2. Data Sources

| Source | File | Description |
|--------|------|-------------|
| FDIC Call Reports | `call-reports-balance-sheets-Jan2026.dta` (2.66 GB) | Quarterly balance-sheet data for all U.S. banks |
| FDIC Call Reports | `call-reports-income-statements-Jan2026.dta` (719 MB) | Quarterly income-statement data |
| FDIC | `EDOOrders.csv` | Enforcement & Disciplinary Orders |
| OCC | `occ_old.xlsx`, `occ_new.csv` | Office of the Comptroller of the Currency enforcement actions (historical + recent) |
| FDIC | `failures.csv` | Bank failure list |
| World Bank | `macrodata.csv` | U.S. macroeconomic indicators (GDP, inflation, unemployment, etc.) |
| FRED | `interest_rates.csv` | Monthly Federal Funds effective rate |

---

## 3. Data Preprocessing Pipeline

The preprocessing pipeline is implemented in three sequential R Markdown notebooks and produces a model-ready CSV dataset.

```mermaid
graph LR
    A["Raw Stata Files<br/>(Balance Sheets + Income Statements)"] --> B["01_data_exploration.Rmd<br/>Merge, prune columns, EDA"]
    B --> C["02_data_cleaning.Rmd<br/>Filter, clean, engineer<br/>intra-year features"]
    C --> D["03_data_preparation.Rmd<br/>Targets, ratios, rolling stats,<br/>macro variables, growth rates"]
    D --> E["df_model.csv<br/>407,763 rows × 60 columns"]
```

### 3.1 Data Exploration (`01_data_exploration.Rmd`)

- **Loaded** two core FDIC Call Report files (balance sheets and income statements) in Stata `.dta` format.
- **Pruned ~120 granular/redundant columns**, removing:
  - Detailed deposit breakdowns by size, maturity, and domestic/foreign classification
  - Quarterly average balances (`qtr_avg_*`)
  - Maturity-band breakdowns for securities, loans & leases
  - Brokered-deposit detail, interest-rate derivative notional amounts
  - Detailed interest income/expense by loan/deposit type, trading revenue sub-items
- **Merged** the two datasets on `(id_rssd, date)` into a single unified panel.
- **Encoded dates**: Converted the integer date encoding (origin: 1960 Q1) into explicit `year`, `qtr`, and calendar date fields.
- **Key EDA findings**:
  - Panel dimensions, bank entry/exit patterns, lifespan distributions
  - Missingness profile across all variables
  - Quarterly seasonality analysis for assets, loans, deposits, and equity

**Output**: `df.rds` (merged panel), `bank_panel.rds` (per-bank quarter counts)

### 3.2 Data Cleaning (`02_data_cleaning.Rmd`)

Seven cleaning steps were applied:

| Step | Description | Rationale |
|------|------------|-----------|
| 1 | **U.S.-only filter** — Keep `cntry_nm == "UNITED STATES"` | Foreign banks follow different regulatory standards |
| 2 | **Drop start-up phase** — Remove each bank's first 3 years (by opening date) | Eliminates start-up growth artefacts |
| 3 | **Remove short-lived banks** — Banks with < 17 quarters (~4 years) of data | Insufficient history for rolling features |
| 4 | **Engineer intra-year features** — QoQ changes within each bank-year, within-year SD, mean level, and worst single-quarter decline for assets, loans, deposits, equity | Captures quarterly volatility and stress within years |
| 5 | **Collapse to annual (Q4)** — Keep only Q4 year-end rows, exclude 2025 | Standardizes to annual snapshots at regulatory reporting date |
| 6 | **Winsorise small banks** — Remove bottom 1% of assets per year | Micro-banks behave differently and distort estimates |
| 7 | **Deduplicate** — Keep record with largest total assets per (bank, year) | Ensures one observation per bank per year |

**Output**: `df_clean.rds` — cleaned annual panel

### 3.3 Data Preparation (`03_data_preparation.Rmd`)

This notebook constructs target variables, engineers features, and assembles the final modelling dataset.

#### 3.3.1 Target Variable Construction

A composite binary **`crisis`** target was built from **six sources**, each applied with a one-year lead (features at year *t* predict events at year *t+1*):

| Component Flag | Source | Join Key | Description |
|---------------|--------|----------|-------------|
| `notice_flag` | FDIC Enforcement Orders | `id_fdic_cert` | Bank received an FDIC regulatory enforcement order |
| `occ_old_flag` | OCC Historical Actions | `id_thrift` | Historical OCC enforcement action (thrift institutions) |
| `occ_new_flag` | OCC Recent Actions | `id_occ` | Recent OCC enforcement action |
| `fail_flag` | FDIC Bank Failures | `id_fdic_cert` | Bank failed the following year |
| `loss_flag` | Internal (balance sheet) | — | Bank posted a net loss (`ytdnetinc < 0`) the following year |
| `critically_undercapitalized_flag` | Internal (balance sheet) | — | Equity-to-assets ratio fell below 2% (PCA threshold) the following year |

**`crisis = 1`** if *any* of the six flags fire. An auxiliary **`growth`** target (income grew ≥ 25% YoY) was also constructed.

#### 3.3.2 Temporal Filter

The panel was restricted to **years ≥ 1978** to align with macroeconomic data availability and regulatory regime relevance.

---

## 4. Feature Engineering

The final model-ready dataset contains **60 columns** (2 identifiers, 2 targets, 56 features). Features are organized into 10 logical categories:

### Feature Categories

| Category | Count | Features |
|----------|-------|----------|
| **Balance-sheet levels** | 12 | `assets`, `equity`, `ln_tot_gross`, `deposits`, `liab_tot`, `cash`, `securities`, `llres`, `fixed_ass`, `oreo`, `othbor_liab`, `subdebt` |
| **Income statement & staffing** | 4 | `ytdnonint_inc`, `ytdnonint_exp`, `num_employees`, `age` |
| **Financial ratios** | 5 | `capital_ratio`, `roa`, `roe`, `nim`, `cost_of_funding` |
| **YoY growth rates** | 5 | `asset_growth`, `deposit_growth`, `loan_growth`, `liab_growth`, `equity_growth` |
| **Ratio changes (pp)** | 5 | `capital_ratio_chg`, `roa_chg`, `roe_chg`, `nim_chg`, `cost_of_funding_chg` |
| **Rolling 3-year statistics** | 6 | `equity_sd_3y`, `assets_sd_3y`, `loans_sd_3y`, `deposits_sd_3y`, `netinc_sd_3y`, `roa_sd_3y` |
| **Loan composition** | 4 | `prop_ln_re`, `prop_ln_ci`, `prop_ln_cons`, `prop_ln_agr` |
| **Deposit composition** | 1 | `prop_demand_dep` |
| **Intra-year dynamics** | 8 | `assets_sd_intra`, `loans_sd_intra`, `deposits_sd_intra`, `equity_sd_intra`, `assets_max_decline`, `loans_max_decline`, `deposits_max_decline`, `equity_max_decline` |
| **Macroeconomic** | 6 | `gdp_growth`, `inflation`, `unemployment`, `real_int_rate`, `pop_growth`, `fed_funds_rate` |

### Outlier Treatment

Implausible values were capped before final assembly:
- |ROA| > 100% → NA
- Capital ratio outside [0, 1] → NA
- NPL ratio outside [0, 1] → NA
- |NIM| > 50% → NA
- |Growth rates| > 500% → NA

### Pairwise Correlation Check

A pairwise correlation matrix was computed to identify highly correlated feature pairs (|r| > 0.8) for potential exclusion in linear models.

---

## 5. Resulting Dataset

| Property | Value |
|----------|-------|
| **Total rows** | 407,763 bank-year observations |
| **Total columns** | 60 (2 IDs + 2 targets + 56 features) |
| **Unique banks** | 20,525 |
| **Year range** | 1978 – 2024 |
| **Crisis rate** | 8.42% (34,325 positive / 373,438 negative) |
| **Missing values** | Rolling 3-yr stats: ~10%, Growth rates: ~5%, Most others: < 1% |

---

## 6. Train / Validation / Test Splitting Strategy

A **strictly temporal split** was used to prevent data leakage. One-year gaps between windows ensure that target labels (which look one year ahead) do not leak into adjacent training/evaluation features.

| Split | Years | Rows | Purpose |
|-------|-------|------|---------|
| **Train** | 1978 – 2012 | 349,575 | Model fitting |
| **Gap** | 2013 | — | Prevents label leakage |
| **Validation** | 2014 – 2017 | 23,127 | Hyperparameter tuning, threshold selection |
| **Gap** | 2018 | — | Prevents label leakage |
| **Test** | 2019 – 2023 | 23,385 | Final held-out evaluation |

### Cross-Validation

Within the training window, a **gapped expanding-window temporal CV** scheme with 5 folds was used. Each fold uses the last 5 years of training as one-year validation windows, with a 1-year gap between training and validation within each fold. This mirrors the outer split logic and ensures temporal integrity during hyperparameter search.

---

## 7. Models

Five classification models were trained:

### 7.1 Logistic Regression (Baseline)

- **Preprocessing**: Median imputation → winsorisation (1st/99th percentile) → standardisation (all statistics fit on training only)
- **Feature selection**: Iterative VIF-based drop (threshold = 10) to remove multicollinear features
- **Class balancing**: `class_weight="balanced"`
- **Features retained**: 43 (after VIF reduction from 56)

### 7.2 LASSO (L1-Regularised Logistic Regression)

- Same preprocessing as logistic regression
- **Regularisation**: C selected via temporal CV maximising PR-AUC
- **Search space**: `C ∈ logspace(-3, 2, 20)`
- **Best C**: 0.001
- **Non-zero coefficients**: 28 out of 56

### 7.3 XGBoost

- **Hyperparameter tuning**: 100 Optuna trials with TPE sampler, maximising CV PR-AUC
- **Early stopping**: 50 rounds, max 2,000 estimators per trial
- **No preprocessing**: Trees handle NaN natively; only inf → NaN conversion
- **Best hyperparameters**:

| Parameter | Value |
|-----------|-------|
| `max_depth` | 10 |
| `learning_rate` | 0.065 |
| `min_child_weight` | 200 |
| `subsample` | 0.603 |
| `colsample_bytree` | 0.833 |
| `reg_lambda` | 7.349 |
| `scale_pos_weight` | 5.831 |
| `n_estimators` (best iter) | 170 |
| **CV PR-AUC** | **0.720** |

### 7.4 LightGBM

- Same tuning framework as XGBoost (100 Optuna trials, temporal CV, early stopping)
- **Best hyperparameters**:

| Parameter | Value |
|-----------|-------|
| `num_leaves` | 147 |
| `learning_rate` | 0.025 |
| `min_child_samples` | 24 |
| `subsample` | 0.874 |
| `colsample_bytree` | 0.720 |
| `reg_lambda` | 0.003 |
| `scale_pos_weight` | 10.212 |
| `n_estimators` (best iter) | 349 |
| **CV PR-AUC** | **0.718** |

### 7.5 Random Forest

- **Preprocessing**: Median imputation (RF doesn't handle NaN natively)
- 100 Optuna trials
- **Best hyperparameters**:

| Parameter | Value |
|-----------|-------|
| `n_estimators` | 400 |
| `max_depth` | 24 |
| `min_samples_split` | 37 |
| `min_samples_leaf` | 30 |
| `max_features` | 0.5 |
| `class_weight` | `balanced_subsample` |
| **CV PR-AUC** | **0.708** |

---

## 8. Calibration & Threshold Selection

Operating thresholds were selected by **maximising the F2 score** on the validation set (F2 weights recall 2× over precision, appropriate for an early-warning system where missing a deteriorating bank is costlier than a false alarm).

| Model | Threshold | F2 | Precision | Recall | Brier Score |
|-------|-----------|------|-----------|--------|-------------|
| Logit | 0.506 | 0.512 | 0.257 | 0.682 | 0.121 |
| LASSO | 0.505 | 0.522 | 0.277 | 0.670 | 0.117 |
| XGBoost | 0.385 | 0.580 | 0.350 | 0.694 | 0.054 |
| LightGBM | 0.511 | 0.585 | 0.364 | 0.691 | 0.068 |
| Random Forest | 0.408 | 0.582 | 0.353 | 0.695 | 0.063 |

---

## 9. Results

### 9.1 Validation Set Performance

| Model | PR-AUC | ROC-AUC | Brier | Recall@0.5 | Precision@0.5 | F1@0.5 |
|-------|--------|---------|-------|------------|----------------|--------|
| Logit | 0.429 | 0.851 | 0.121 | 0.685 | 0.251 | 0.366 |
| LASSO | 0.437 | 0.855 | 0.117 | 0.675 | 0.271 | 0.387 |
| **XGBoost** | **0.534** | **0.896** | **0.054** | 0.623 | 0.420 | **0.502** |
| LightGBM | 0.526 | 0.895 | 0.068 | **0.692** | 0.356 | 0.470 |
| Random Forest | 0.517 | 0.892 | 0.063 | 0.621 | 0.416 | 0.498 |

### 9.2 Test Set Performance (Held-Out: 2019–2023)

> [!IMPORTANT]  
> The test set was only touched once in the final evaluation script (`10_evaluation.py`). No model selection or threshold tuning was performed on test data.

| Model | PR-AUC | ROC-AUC | Brier | Sensitivity | Specificity | G-mean | Type I Error | Type II Error | R@P50 |
|-------|--------|---------|-------|-------------|-------------|--------|--------------|---------------|-------|
| Logit | 0.307 | 0.798 | 0.081 | 0.445 | 0.945 | 0.649 | 0.055 | 0.555 | 0.213 |
| LASSO | 0.329 | 0.816 | 0.085 | 0.470 | 0.948 | 0.668 | 0.052 | 0.530 | 0.272 |
| XGBoost | 0.413 | 0.855 | 0.056 | 0.617 | 0.929 | 0.757 | 0.071 | 0.383 | 0.378 |
| **LightGBM** | **0.430** | **0.860** | **0.064** | 0.596 | **0.945** | **0.751** | **0.055** | 0.404 | **0.434** |
| Random Forest | 0.414 | 0.852 | 0.083 | **0.638** | 0.903 | 0.759 | 0.097 | **0.362** | 0.417 |

### Key Findings

1. **Gradient boosting methods (XGBoost, LightGBM) significantly outperform linear baselines** — PR-AUC improved from ~0.31–0.33 (logit/LASSO) to ~0.41–0.43 on test data, a roughly 30% relative improvement.
2. **LightGBM achieved the best test PR-AUC (0.430)** and best ROC-AUC (0.860), with the best Recall@Precision=0.50 (0.434).
3. **Random Forest achieved the highest sensitivity (0.638)** — it catches the most distressed banks, but at the cost of more false positives (Type I error = 9.7% vs 5.5–7.1% for other models).
4. **All tree ensemble models achieve Brier scores of 0.056–0.083**, indicating reasonably well-calibrated probability estimates.
5. **Val-to-test degradation is modest**, confirming the temporal split strategy prevents overfitting to the validation window.

---

## 10. Interpretability — SHAP Analysis

TreeSHAP values were computed on the test set using the best XGBoost model. The **top 10 most important features** by mean |SHAP|:

| Rank | Feature | Mean |SHAP| | Interpretation |
|------|---------|--------------|----------------|
| 1 | `roa` | 0.908 | **Return on Assets** — by far the dominant predictor; low/negative ROA strongly predicts deterioration |
| 2 | `securities` | 0.437 | Securities holdings — proxy for asset composition and liquidity |
| 3 | `cost_of_funding` | 0.424 | Higher funding costs signal stress |
| 4 | `oreo` | 0.238 | Other Real Estate Owned — a direct measure of distressed assets |
| 5 | `roe` | 0.200 | Return on Equity — profitability from shareholder perspective |
| 6 | `unemployment` | 0.184 | Macro control — systemic economic stress |
| 7 | `cash` | 0.157 | Cash holdings — liquidity buffer indicator |
| 8 | `pop_growth` | 0.153 | Population growth — proxy for market growth/contraction |
| 9 | `roa_sd_3y` | 0.149 | 3-year ROA volatility — earnings instability |
| 10 | `equity_max_decline` | 0.141 | Worst quarterly equity drop — captures acute capital stress |

> [!NOTE]
> The dominance of `roa` (mean |SHAP| = 0.908, more than 2× the next feature) underscores that **profitability is the single strongest early-warning signal** for bank deterioration.


## 12. Project Structure & Code Organisation

```
Code/
├── code/
│   ├── 01_data_exploration.Rmd      # EDA, merging, column pruning
│   ├── 02_data_cleaning.Rmd         # Filtering, intra-year features, annual collapse
│   ├── 03_data_preparation.Rmd      # Targets, features, macro merge, export
│   ├── 04_splits.py                 # Temporal train/val/test splits + CV folds
│   ├── 05_baselines_logit_lasso.py  # Logistic regression + LASSO
│   ├── 06_train_xgboost.py          # XGBoost + Optuna tuning
│   ├── 07_train_lightgbm.py         # LightGBM + Optuna tuning
│   ├── 08_train_rf.py               # Random Forest + Optuna tuning
│   ├── 09_calibration.py            # Calibration curves + F2 threshold selection
│   ├── 10_evaluation.py             # Test-set evaluation (single use)
│   ├── 11_shap_analysis.py          # TreeSHAP interpretability
│   ├── 12_symmetry_test.py          # Deterioration vs growth driver comparison
│   ├── 13_robustness.py             # Time stability, size groups, permutation, ablation
│   └── src/
│       ├── config.py                # Centralised paths, labels, split years, seed
│       └── splits.py                # Split functions + CV fold iterator
├── data/
│   ├── raw_data/                    # 8 source files (unchanged)
│   └── processed_data/              # df.rds → df_clean.rds → df_model.csv + splits.csv
├── models/                          # Persisted model artefacts (11 files)
└── results/
    ├── metrics/                     # All CSV metric files (16 files)
    ├── logs/                        # Optuna SQLite databases
    └── shap/                        # Cached SHAP arrays
```

---


