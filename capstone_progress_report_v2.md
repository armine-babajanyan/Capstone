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


# Capstone Progress Report (v2) — Predicting Bank Financial Deterioration & Growth

**Author:** Armine Babajanyan  
**Date:** May 2, 2026

---

## 1. Project Overview

This project has evolved into a dual-target machine learning pipeline designed to predict both **financial deterioration** (crisis) and **rapid expansion** (growth) in U.S. commercial banks one year ahead. By predicting both tails of the performance distribution, we aim to understand whether the drivers of bank failure are simply the inverse of the drivers of success, or if asymmetric risks exist.

The pipeline now spans 19 sequential stages, from raw data ingestion to advanced robustness testing and symmetry analysis.

---

## 2. Updated Project Structure & Pipeline

The pipeline has been re-organised and expanded to support multi-target modeling and deeper interpretability:

```mermaid
graph TD
    A["Raw FDIC/Macro Data"] --> B["01–03 Preprocessing"]
    B --> C["04 Feature–Target EDA"]
    C --> D["05 Temporal Splits"]
    D --> E["06–09 Statistical Models<br/>(Logit, Hazard, GEE, Mundlak)"]
    D --> F["10–12 ML Ensembles<br/>(XGB, LGBM, RF)"]
    E & F --> G["13 Calibration & Thresholds"]
    G --> H["14 Final Evaluation"]
    H --> I["15–19 Interpretability & Robustness"]
```

### Script Directory (`code/`)
1.  `01_data_exploration.Rmd`: Merging FDIC Call Reports (Balance Sheets + Income Statements).
2.  `02_data_cleaning.Rmd`: Filtering U.S. banks, handling start-ups, and annualizing data.
3.  `03_data_preparation.Rmd`: Constructing `crisis` and `growth` targets and engineering 60 features.
4.  `04_feature_target_eda.Rmd`: **[NEW]** Comprehensive univariate/bivariate analysis justifying the feature set.
5.  `05_splits.py`: Temporal splitting with gapped windows to prevent label leakage.
6.  `06_baselines_logit_lasso.py`: Logistic regression and LASSO baselines.
7.  `07_hazard_shumway.py`: **[NEW]** Discrete-time Hazard model (Shumway style) for survival analysis.
8.  `08_mixed_effects_logit.py`: **[NEW]** Mundlak-corrected mixed-effects logistic regression.
9.  `09_gee.py`: **[NEW]** Generalized Estimating Equations (GEE) for panel correlation.
10. `10_train_xgboost.py`: XGBoost with Optuna hyperparameter tuning.
11. `11_train_lightgbm.py`: LightGBM with Optuna hyperparameter tuning.
12. `12_train_rf.py`: Random Forest with Optuna hyperparameter tuning.
13. `13_calibration.py`: Probability calibration and F2-score threshold selection.
14. `14_evaluation.py`: Multi-target evaluation on the held-out test set (2019–2023).
15. `15_shap_analysis.py`: TreeSHAP for feature importance and local explanations.
16. `16_symmetry_test.py`: **[NEW]** Comparing SHAP drivers of Crisis vs. Growth.
17. `17_robustness.py`: **[NEW]** Time stability, size subgroups, and feature ablation.
18. `18_global_interpretability.py`: **[NEW]** Consensus heatmaps across all model families.
19. `19_symmetry_mirror_chart.py`: **[NEW]** Visualizing the "mirror" relationship between success and failure.

---

## 3. Expanded Exploratory Data Analysis (`04_feature_target_eda.Rmd`)

A new justification layer was added to demonstrate that the chosen features carry predictive signal.

### 3.1 Statistical Discrimination
We quantified the difference in feature distributions between crisis and non-crisis banks using **Cohen's d** (effect size).

*   **Large Effects (|d| > 0.8):** `roa`, `equity_max_decline`, `capital_ratio`.
*   **Medium Effects (0.5–0.8):** `securities`, `cost_of_funding`, `roa_sd_3y`.
*   **Finding:** Over 70% of engineered features show a statistically significant difference (Wilcoxon p < 0.05) with at least a "small" effect size (|d| > 0.2).

### 3.2 Portfolio Composition
New visualizations compare the average asset and liability structures:
*   **Loan Composition:** Crisis banks tend to have higher concentrations in Real Estate loans and lower shares of Agricultural loans compared to healthy banks.
*   **Deposit Composition:** Crisis banks rely significantly more on **time deposits** (CDs) than **demand deposits**, indicating higher funding costs and lower liquidity.

---

## 4. Modeling Advancements

### 4.1 New Model Families
We moved beyond simple classification to account for the **panel nature** of bank data:
*   **Hazard Models:** Capture the "time-to-failure" aspect using a Shumway-style discrete-time approach.
*   **GEE & Mixed Effects:** Account for within-bank correlation over time, ensuring that repeated observations of the same bank don't artificially deflate standard errors.

### 4.2 Multi-Target Strategy
Models are now trained independently for:
1.  **`crisis`**: Predicts failure, regulatory orders, or technical insolvency.
2.  **`growth`**: Predicts top-quartile income growth (≥ 25% YoY).

---

## 5. Performance Summary (Test Set: 2019–2023)

The following results reflect the performance on the most recent held-out data:

| Model | Target | PR-AUC | ROC-AUC | Recall | Precision | G-mean |
|-------|--------|--------|---------|--------|-----------|--------|
| **LightGBM** | **Crisis** | **0.199** | **0.784** | 0.418 | 0.113 | 0.631 |
| XGBoost | Crisis | 0.188 | 0.787 | 0.506 | 0.085 | 0.683 |
| Random Forest | Crisis | 0.169 | 0.796 | 0.424 | 0.120 | 0.637 |
| Logit (Baseline)| Crisis | 0.065 | 0.732 | 0.597 | 0.035 | 0.675 |
| | | | | | | |
| **LightGBM** | **Growth** | **0.294** | **0.726** | 0.264 | 0.347 | 0.496 |
| XGBoost | Growth | 0.290 | 0.712 | 0.313 | 0.335 | 0.534 |
| GEE | Growth | 0.189 | 0.649 | 0.858 | 0.148 | 0.513 |

> [!NOTE]
> PR-AUC is significantly higher for the **Growth** target (~0.29) than for the **Crisis** target (~0.20), suggesting that rapid expansion is more "regular" and easier to predict from financial ratios than sudden distress events.

---

## 6. Interpretability & Symmetry (`15–16`)

### 6.1 Driver Symmetry
We tested the hypothesis: *"Are the drivers of growth just the opposite of the drivers of crisis?"*
Using the **Spearman Rank Correlation** of SHAP curves:
*   **High Symmetry (rho > 0.8):** `roa`, `capital_ratio`, `cost_of_funding`. These are linear drivers; high values predict one outcome, low values predict the other.
*   **Asymmetry (rho < 0.4):** `asset_growth`, `securities`. For example, extreme asset growth is a strong predictor of *both* future growth (momentum) and future crisis (over-extension), creating a U-shaped risk profile.

---

## 7. Robustness & Stability (`17`)

The robustness suite ensures the model isn't a "black box" that fails under different conditions:

1.  **Time Stability:** PR-AUC remains stable across the 2019–2023 test window, despite the COVID-19 shock in 2020.
2.  **Size Subgroups:** The model performs best on **Mid-sized banks (Q2-Q3)**. It is slightly less accurate for the "Too Big to Fail" (Q4) group, which likely has more complex off-balance-sheet risks.
3.  **Ablation Study:** Removing the **Profitability** feature group (`roa`, `nim`, etc.) causes the largest drop in PR-AUC (~35%), confirming that earnings are the primary lead indicator.

---

## 8. Next Steps

1.  **Consensus Visualization:** Finalizing the "Mirror Charts" that visually overlay crisis and growth drivers for the final paper.
2.  **Policy Implications:** Mapping model predictions to specific regulatory thresholds to see if the ML approach could have flagged 2023 failures (e.g., SVB, Signature) earlier than traditional CAMELS-based metrics.
3.  **Export to Final Document:** Converting this report and the EDA notebook into a unified LaTeX-formatted technical appendix.

---
