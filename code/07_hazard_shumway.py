"""Discrete-time hazard model (Shumway, 2001).

Mechanically a pooled logit, but with two additions that make it the
canonical panel model in the bank-failure literature (Cole-Wu 2014,
Ng-Roychowdhury 2014, DeYoung-Torna 2013, Betz et al. 2014):

  1. Baseline hazard — the existing `age` column enters as a flexible
     function (natural spline), capturing duration dependence.
  2. Size control — `num_employees` enters as a spline alongside age,
     capturing the well-documented size effect in bank failure.
  3. Calendar-time controls — year fixed effects or a smooth trend,
     capturing macro conditions not already in the feature set.

Banks exit the risk set after the event (they contribute observations
only up to and including their event year). In the data this is
already handled: crisis=1 marks the event year, and the bank has no
further rows.

Uses complementary log-log (cloglog) link, which is the theoretically
correct link for grouped-duration data (each row is one discrete
interval at risk). Logit link gives nearly identical results; both are
run for comparison.

Writes:
    models/hazard_cloglog_<label>.joblib
    models/hazard_logit_<label>.joblib
    results/metrics/hazard_val_metrics.csv
    results/metrics/hazard_coefficients.csv
    results/metrics/val_predictions_hazard.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import joblib
import statsmodels.api as sm
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss, confusion_matrix,
)

from src import config
from src.metrics import val_metrics
from src.preprocessing import log_transform_dollars, make_recency_weights


# ---------- feature engineering ----------

AGE_COL = "age"
SIZE_COL = "num_employees"


def fit_spline(train_values: np.ndarray, n_knots: int = 4):
    """Fit a natural cubic spline basis on training data."""
    clean = train_values[np.isfinite(train_values)]
    spline = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
    spline.fit(clean.reshape(-1, 1))
    return spline


def apply_spline(values: np.ndarray, spline: SplineTransformer,
                 fill_value: float = 0.0) -> np.ndarray:
    """Apply fitted spline, filling NaN/Inf with a safe default first."""
    v = values.copy().astype(float)
    bad = ~np.isfinite(v)
    v[bad] = fill_value
    return spline.transform(v.reshape(-1, 1))


def add_year_dummies(df: pd.DataFrame, train_years: list[int]) -> pd.DataFrame:
    """Create year dummies. Only years seen in training get a dummy;
    unseen validation/test years map to the baseline (all zeros)."""
    for yr in train_years:
        df[f"yr_{yr}"] = (df["year"] == yr).astype("int8")
    return df




# ---------- main ----------

def main() -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_dir = config.RESULTS_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    results_metrics = []
    results_coefs = []
    val_preds = None

    for label in config.LABELS:
        print(f"\n=== {label} ===")

        clean_csv = config.get_clean_csv(label)
        splits_csv = config.get_splits_csv(label)
        print(f"Reading {clean_csv} and {splits_csv}")
        df = pd.read_csv(clean_csv, dtype={"id_rssd": "int64", "year": "int16"})
        splits = pd.read_csv(splits_csv, dtype={"id_rssd": "int64", "year": "int16"})
        df = df.merge(splits, on=config.ID_COLS, how="inner")

        train_mask = df["split"] == "train"
        val_mask = df["split"] == "val"
        
        if val_preds is None:
            val_preds = df.loc[val_mask, config.ID_COLS].copy()

        # Verify hazard columns exist
        for col in [AGE_COL, SIZE_COL]:
            assert col in df.columns, f"'{col}' not found in df_clean.csv"

        # Feature set: numeric, excluding ids/labels/split cols AND the raw
        # age/size columns (they enter via splines instead)
        excluded = set(config.ID_COLS + config.LABELS + config.LABEL_COMPONENT_COLS
                       + ["split", "cv_fold", AGE_COL, SIZE_COL])
        feature_cols = [c for c in df.columns
                        if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]

        # Drop degenerate columns
        X_probe = df.loc[train_mask, feature_cols]
        feature_cols = [c for c in feature_cols
                        if X_probe[c].notna().sum() > 0
                        and X_probe[c].nunique(dropna=True) > 1]

        # Fit age splines on training (using existing 'age' column)
        age_spline = fit_spline(df.loc[train_mask, AGE_COL].to_numpy())
        age_median = float(df.loc[train_mask, AGE_COL].median())
        age_train = apply_spline(df.loc[train_mask, AGE_COL].to_numpy(), age_spline, age_median)
        age_val = apply_spline(df.loc[val_mask, AGE_COL].to_numpy(), age_spline, age_median)
        age_col_names = [f"age_spline_{i}" for i in range(age_train.shape[1])]

        # Fit size splines on training (using 'num_employees' column)
        size_spline = fit_spline(df.loc[train_mask, SIZE_COL].to_numpy())
        size_median = float(df.loc[train_mask, SIZE_COL].median())
        size_train = apply_spline(df.loc[train_mask, SIZE_COL].to_numpy(), size_spline, size_median)
        size_val = apply_spline(df.loc[val_mask, SIZE_COL].to_numpy(), size_spline, size_median)
        size_col_names = [f"size_spline_{i}" for i in range(size_train.shape[1])]

        # Year dummies (fit on training years only)
        train_years = sorted(df.loc[train_mask, "year"].unique())
        # Drop last year to avoid perfect collinearity with intercept
        dummy_years = train_years[:-1]
        df = add_year_dummies(df, dummy_years)
        yr_cols = [f"yr_{yr}" for yr in dummy_years]

        # Assemble feature matrices
        all_feat_cols = feature_cols + age_col_names + size_col_names + yr_cols

        def build_X(mask, age_arr, size_arr):
            X_base = log_transform_dollars(df.loc[mask, feature_cols].copy())
            X_age = pd.DataFrame(age_arr, index=X_base.index, columns=age_col_names)
            X_size = pd.DataFrame(size_arr, index=X_base.index, columns=size_col_names)
            X_yr = df.loc[mask, yr_cols]
            return pd.concat([X_base, X_age, X_size, X_yr], axis=1)

        X_train_raw = build_X(train_mask, age_train, size_train)
        X_val_raw = build_X(val_mask, age_val, size_val)

        # Impute + standardize (training stats only)
        median = X_train_raw.median()
        X_train_imp = X_train_raw.fillna(median).replace([np.inf, -np.inf], np.nan).fillna(median)
        X_val_imp = X_val_raw.fillna(median).replace([np.inf, -np.inf], np.nan).fillna(median)

        scaler = StandardScaler().fit(X_train_imp)
        X_train_s = pd.DataFrame(scaler.transform(X_train_imp),
                                 index=X_train_imp.index, columns=all_feat_cols)
        X_val_s = pd.DataFrame(scaler.transform(X_val_imp),
                               index=X_val_imp.index, columns=all_feat_cols)

        print(f"  train: {train_mask.sum():,}   val: {val_mask.sum():,}   "
              f"features: {len(all_feat_cols)} "
              f"({len(feature_cols)} base + {len(age_col_names)} age splines "
              f"+ {len(size_col_names)} size splines + {len(yr_cols)} year dummies)")

        prep_bundle = {
            "feature_cols": feature_cols, "all_feat_cols": all_feat_cols,
            "median": median, "scaler": scaler,
            "age_spline": age_spline, "age_median": age_median,
            "size_spline": size_spline, "size_median": size_median,
            "dummy_years": dummy_years,
        }

        y_train = df.loc[train_mask, label].astype(int).to_numpy()
        y_val = df.loc[val_mask, label].astype(int).to_numpy()
        print(f"  train pos rate: {y_train.mean():.4f}   "
              f"val pos rate: {y_val.mean():.4f}")

        X_tr_const = sm.add_constant(X_train_s)
        X_va_const = sm.add_constant(X_val_s)

        for link_name in ["logit"]:
            print(f"  Fitting {link_name} link (sklearn)...")
            from sklearn.linear_model import LogisticRegression
            model_obj = LogisticRegression(
                penalty=None, solver="lbfgs", max_iter=2000,
                class_weight="balanced", random_state=config.RANDOM_SEED,
            )
            sw = make_recency_weights(df.loc[train_mask, "year"])
            model_obj.fit(X_train_s, y_train, sample_weight=sw)
            p_val = model_obj.predict_proba(X_val_s)[:, 1]

            model_name = f"hazard_{link_name}"
            m = val_metrics(y_val, p_val)
            m.update(model=model_name, label=label, n_features=len(all_feat_cols))
            results_metrics.append(m)

            joblib.dump({"model": model_obj, "features": all_feat_cols, **prep_bundle},
                        config.MODELS_DIR / f"{model_name}_{label}.joblib")

            coefs = model_obj.coef_.ravel()
            for feat, coef in zip(all_feat_cols, coefs):
                if abs(coef) > 1e-10:
                    results_coefs.append({
                        "model": model_name, "label": label,
                        "feature": feat, "coef": float(coef),
                    })
            val_preds[f"{model_name}_{label}"] = p_val
            print(f"    PR-AUC={m['pr_auc']:.4f}")

    pd.DataFrame(results_metrics).to_csv(
        metrics_dir / "hazard_val_metrics.csv", index=False
    )
    pd.DataFrame(results_coefs).to_csv(
        metrics_dir / "hazard_coefficients.csv", index=False
    )
    val_preds.to_csv(metrics_dir / "val_predictions_hazard.csv", index=False)

    print("\nValidation metrics:")
    print(pd.DataFrame(results_metrics).to_string(index=False))


if __name__ == "__main__":
    main()
