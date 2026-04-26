"""GPBoost — gradient boosting with grouped random effects (Sigrist, 2022).

The panel-aware counterpart to XGBoost. Combines gradient-boosted trees
(learning nonlinear feature effects) with a random-intercept layer per
bank (soaking up unobserved bank-level heterogeneity like management
quality, business model, charter type).

The practical benefit for SHAP: pooled trees blend bank identity into
feature splits; GPBoost cleanly separates feature effects from bank
identity, giving cleaner SHAP attribution.

For prediction on unseen banks, the random intercept falls back to zero
(the population mean), same as mixed-effects logit. Predictive gains
over pooled XGBoost are typically small on this data, but the
attribution improvement matters for the symmetry test.

Override trial budget with N_TRIALS env var (default 50).

Writes:
    models/gpboost_<label>.json
    models/gpboost_<label>.features.json
    results/metrics/gpboost_val_metrics.csv
    results/metrics/gpboost_best_params.json
    results/metrics/val_predictions_gpboost.csv
    results/logs/optuna_gpboost.db
"""
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import optuna
import gpboost as gpb
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss, confusion_matrix,
)

from src import config
from src.splits import iter_cv_folds
from src.metrics import val_metrics


N_TRIALS = int(os.environ.get("N_TRIALS", 50))
EARLY_STOPPING_ROUNDS = 50
MAX_N_ESTIMATORS = 1000



# ---------- CV fold translation ----------

def positional_cv_folds(df_full: pd.DataFrame, train_mask: pd.Series):
    pos = pd.Series(np.arange(train_mask.sum()), index=df_full.index[train_mask])
    out = []
    for _k, tr_idx, va_idx in iter_cv_folds(df_full):
        out.append((pos.loc[tr_idx].to_numpy(), pos.loc[va_idx].to_numpy()))
    return out


# ---------- Optuna objective ----------

def make_objective(X_train: np.ndarray, y_train: np.ndarray,
                   group_train: np.ndarray, cv_folds,
                   feature_names: list[str]):
    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "verbose": -1,
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 1e-2, 2e-1, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 200),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq": 1,
            "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
        }
        fold_scores = []
        for tr_pos, va_pos in cv_folds:
            Xtr, Xva = X_train[tr_pos], X_train[va_pos]
            ytr, yva = y_train[tr_pos], y_train[va_pos]
            gtr, gva = group_train[tr_pos], group_train[va_pos]

            gp_model = gpb.GPModel(
                group_data=gtr, likelihood="bernoulli_logit"
            )
            gp_model.set_prediction_data(group_data_pred=gva)

            dtrain = gpb.Dataset(Xtr, ytr, feature_name=feature_names)
            dval = gpb.Dataset(Xva, yva, feature_name=feature_names)

            bst = gpb.train(
                params=params,
                train_set=dtrain,
                gp_model=gp_model,
                num_boost_round=MAX_N_ESTIMATORS,
                valid_sets=[dval],
                callbacks=[
                    gpb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                    gpb.log_evaluation(0),
                ],
            )
            pred = bst.predict(
                data=Xva, gp_model=gp_model,
                pred_latent=False,
            )
            # pred may be a dict or array depending on version
            if isinstance(pred, dict):
                p = pred["response_mean"]
            else:
                p = pred
            fold_scores.append(average_precision_score(yva, p))
        return float(np.mean(fold_scores))
    return objective


# ---------- main ----------

def main() -> None:
    print(f"Reading {config.CLEAN_CSV} and {config.SPLITS_CSV}")
    df = pd.read_csv(config.CLEAN_CSV, dtype={"id_rssd": "int64", "year": "int16"})
    splits = pd.read_csv(config.SPLITS_CSV, dtype={"id_rssd": "int64", "year": "int16"})
    df = df.merge(splits, on=config.ID_COLS, how="inner")

    excluded = set(config.ID_COLS + config.LABELS + config.LABEL_COMPONENT_COLS
                   + ["split", "cv_fold"])
    feature_cols = [c for c in df.columns
                    if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]

    train_mask = df["split"] == "train"
    val_mask = df["split"] == "val"

    X_probe = df.loc[train_mask, feature_cols]
    feature_cols = [c for c in feature_cols
                    if X_probe[c].notna().sum() > 0
                    and X_probe[c].nunique(dropna=True) > 1]

    X_train = df.loc[train_mask, feature_cols].to_numpy()
    X_val = df.loc[val_mask, feature_cols].to_numpy()
    group_train = df.loc[train_mask, "id_rssd"].to_numpy()
    group_val = df.loc[val_mask, "id_rssd"].to_numpy()

    print(f"  train: {train_mask.sum():,}   val: {val_mask.sum():,}   "
          f"features: {len(feature_cols)}   "
          f"unique banks train: {len(np.unique(group_train)):,}")

    cv_folds = positional_cv_folds(df, train_mask)
    print(f"  temporal CV folds: {len(cv_folds)}")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_dir = config.RESULTS_DIR / "metrics"
    logs_dir = config.RESULTS_DIR / "logs"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(logs_dir / 'optuna_gpboost.db').as_posix()}"

    all_metrics = []
    all_best_params: dict = {}
    val_preds = df.loc[val_mask, config.ID_COLS].reset_index(drop=True).copy()

    for label in config.LABELS:
        print(f"\n=== {label} ===")
        y_train = df.loc[train_mask, label].astype(int).to_numpy()
        y_val = df.loc[val_mask, label].astype(int).to_numpy()
        print(f"  train pos rate: {y_train.mean():.4f}")

        study = optuna.create_study(
            direction="maximize",
            study_name=f"gpboost_{label}",
            storage=storage,
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=config.RANDOM_SEED),
        )
        existing = len(study.trials)
        to_run = max(N_TRIALS - existing, 0)
        print(f"  existing trials: {existing}   running: {to_run}")
        if to_run > 0:
            objective = make_objective(X_train, y_train, group_train,
                                       cv_folds, feature_cols)
            study.optimize(objective, n_trials=to_run, show_progress_bar=False)

        best_params = dict(study.best_params)
        best_params.update({
            "objective": "binary", "metric": "binary_logloss",
            "verbose": -1, "bagging_freq": 1,
        })
        print(f"  best CV PR-AUC: {study.best_value:.4f}")

        # Refit on full training window
        gp_model = gpb.GPModel(
            group_data=group_train, likelihood="bernoulli_logit"
        )
        gp_model.set_prediction_data(group_data_pred=group_val)

        dtrain = gpb.Dataset(X_train, y_train, feature_name=feature_cols)

        bst = gpb.train(
            params=best_params,
            train_set=dtrain,
            gp_model=gp_model,
            num_boost_round=MAX_N_ESTIMATORS,
            callbacks=[gpb.log_evaluation(0)],
        )

        pred = bst.predict(data=X_val, gp_model=gp_model, pred_latent=False)
        if isinstance(pred, dict):
            p_val = pred["response_mean"]
        else:
            p_val = pred

        m = val_metrics(y_val, p_val)
        m.update(model="gpboost", label=label,
                 cv_pr_auc=float(study.best_value))
        all_metrics.append(m)
        all_best_params[label] = {
            "params": {k: v for k, v in best_params.items()
                       if k not in ("objective", "metric", "verbose", "bagging_freq")},
            "cv_pr_auc": float(study.best_value),
        }

        model_path = config.MODELS_DIR / f"gpboost_{label}.json"
        bst.save_model(str(model_path))
        (config.MODELS_DIR / f"gpboost_{label}.features.json").write_text(
            json.dumps(feature_cols)
        )
        val_preds[f"gpboost_{label}"] = p_val
        print(f"  saved {model_path}")

    pd.DataFrame(all_metrics).to_csv(
        metrics_dir / "gpboost_val_metrics.csv", index=False
    )
    (metrics_dir / "gpboost_best_params.json").write_text(
        json.dumps(all_best_params, indent=2)
    )
    val_preds.to_csv(metrics_dir / "val_predictions_gpboost.csv", index=False)

    print("\nValidation metrics:")
    print(pd.DataFrame(all_metrics).to_string(index=False))


if __name__ == "__main__":
    main()
