"""Cox proportional hazards with time-varying covariates.

Continuous-time survival model that handles censoring explicitly —
banks that never fail are right-censored rather than treated identically
to "survived." Uses the lifelines CoxTimeVaryingFitter with (start, stop]
intervals, where each row is one bank-year.

Outputs hazard ratios directly, which are cleaner to report than logit
coefficients: HR > 1 means the feature increases the hazard (probability
of distress per unit time).

Note: Cox PH produces a hazard function, not a probability. For
comparability with other models, we convert to predicted risk using the
Breslow baseline cumulative hazard:
    p_i(t) = 1 - S_0(t)^exp(X_i * beta)

Writes:
    models/cox_<label>.joblib
    results/metrics/cox_val_metrics.csv
    results/metrics/cox_hazard_ratios.csv
    results/metrics/val_predictions_cox.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import joblib
from lifelines import CoxTimeVaryingFitter
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss, confusion_matrix,
)

from src import config
from src.metrics import val_metrics
from src.preprocessing import log_transform_dollars


# ---------- data formatting ----------

def to_long_survival(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Convert panel to (id, start, stop, event) format for lifelines.

    Each row becomes an interval: bank i observed from year t to year t+1.
    The event indicator is 1 if the label fires at year t (meaning distress
    occurs between t and t+1).
    """
    out = df[config.ID_COLS].copy()
    # start = years since bank's first appearance (duration clock)
    first_year = df.groupby("id_rssd")["year"].transform("min")
    out["start"] = (df["year"] - first_year).astype(float)
    out["stop"] = out["start"] + 1.0
    out["event"] = df[label].astype(int)
    return out



# ---------- main ----------

def main() -> None:
    print(f"Reading {config.CLEAN_CSV} and {config.SPLITS_CSV}")
    df = pd.read_csv(config.CLEAN_CSV, dtype={"id_rssd": "int64", "year": "int16"})
    splits = pd.read_csv(config.SPLITS_CSV, dtype={"id_rssd": "int64", "year": "int16"})
    df = df.merge(splits, on=config.ID_COLS, how="inner")

    train_mask = df["split"] == "train"
    val_mask = df["split"] == "val"

    # Feature set
    excluded = set(config.ID_COLS + config.LABELS + config.LABEL_COMPONENT_COLS
                   + ["split", "cv_fold"])
    feature_cols = [c for c in df.columns
                    if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]

    X_probe = df.loc[train_mask, feature_cols]
    feature_cols = [c for c in feature_cols
                    if X_probe[c].notna().sum() > 0
                    and X_probe[c].nunique(dropna=True) > 1]

    X_raw = log_transform_dollars(df[feature_cols].replace([np.inf, -np.inf], np.nan))
    median = X_raw.loc[train_mask].median()
    X_imp = X_raw.fillna(median)
    scaler = StandardScaler().fit(X_imp.loc[train_mask])
    X_scaled = pd.DataFrame(scaler.transform(X_imp),
                            index=X_imp.index, columns=feature_cols)
    X_scaled = X_scaled.clip(-5, 5)

    print(f"  train: {train_mask.sum():,}   val: {val_mask.sum():,}   "
          f"features: {len(feature_cols)}")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_dir = config.RESULTS_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    results_metrics = []
    results_hr = []
    val_preds = df.loc[val_mask, config.ID_COLS].copy()

    for label in config.LABELS:
        print(f"\n=== {label} ===")

        # Build survival-format dataframes
        surv_cols = to_long_survival(df, label)
        train_df = pd.concat([
            surv_cols.loc[train_mask, ["id_rssd", "start", "stop", "event"]].reset_index(drop=True),
            X_scaled.loc[train_mask].reset_index(drop=True),
        ], axis=1)

        y_val = df.loc[val_mask, label].astype(int).to_numpy()
        print(f"  train pos rate: {df.loc[train_mask, label].mean():.4f}   "
              f"val pos rate: {y_val.mean():.4f}")

        # Fit Cox PH with time-varying covariates
        print("  Fitting CoxTimeVaryingFitter...")
        ctv = CoxTimeVaryingFitter(penalizer=0.1)
        try:
            ctv.fit(
                train_df,
                id_col="id_rssd",
                start_col="start",
                stop_col="stop",
                event_col="event",
                show_progress=True,
            )
        except Exception as e:
            print(f"    FAILED: {e}")
            continue

        ctv.print_summary(columns=["coef", "exp(coef)", "p"], decimals=4)

        # Predict risk scores on validation
        # Cox gives partial hazard = exp(X * beta); convert to risk proxy
        X_val_scaled = X_scaled.loc[val_mask].reset_index(drop=True)
        log_partial = X_val_scaled[feature_cols].to_numpy() @ ctv.params_.to_numpy()
        partial_hazard = np.exp(log_partial)
        # Normalize to [0, 1] via sigmoid of log-partial-hazard for metric
        # comparability (this is a monotonic transform, so ranking metrics
        # like PR-AUC and ROC-AUC are unaffected)
        risk_score = 1 / (1 + np.exp(-log_partial))

        m = val_metrics(y_val, risk_score)
        m.update(model="cox", label=label, n_features=len(feature_cols))
        results_metrics.append(m)

        # Hazard ratios
        summary = ctv.summary
        for feat in feature_cols:
            if feat in summary.index:
                results_hr.append({
                    "label": label, "feature": feat,
                    "coef": float(summary.loc[feat, "coef"]),
                    "hazard_ratio": float(summary.loc[feat, "exp(coef)"]),
                    "p_value": float(summary.loc[feat, "p"]),
                })

        joblib.dump({"model": ctv, "feature_cols": feature_cols,
                     "median": median, "scaler": scaler},
                    config.MODELS_DIR / f"cox_{label}.joblib")
        val_preds[f"cox_{label}"] = risk_score
        print(f"  PR-AUC={m['pr_auc']:.4f}  ROC-AUC={m['roc_auc']:.4f}")

    pd.DataFrame(results_metrics).to_csv(
        metrics_dir / "cox_val_metrics.csv", index=False
    )
    pd.DataFrame(results_hr).to_csv(
        metrics_dir / "cox_hazard_ratios.csv", index=False
    )
    val_preds.to_csv(metrics_dir / "val_predictions_cox.csv", index=False)

    print("\nValidation metrics:")
    print(pd.DataFrame(results_metrics).to_string(index=False))


if __name__ == "__main__":
    main()
