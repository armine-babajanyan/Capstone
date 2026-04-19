"""SHAP analysis for the best tree model per label.

Per Model_Plan.md sec 10:
  * Compute TreeSHAP values on the test set for the best XGBoost model
    for each label (deteriorate_t1, growth_t1).
  * Produce beeswarm summary plot, bar plot of mean |SHAP|, and
    dependence plots for the top-10 features.
  * Cache SHAP arrays to results/shap/ so the symmetry test in
    12_symmetry_test.py does not recompute them.

"Best" here defaults to XGBoost per the plan, but the module exposes
MODEL_FAMILY so you can rerun on LightGBM instead by setting it to "lgbm".

Writes:
    results/shap/shap_values_<label>.npz          (values, base value, X)
    paper/figures/shap_beeswarm_<label>.png
    paper/figures/shap_bar_<label>.png
    paper/figures/shap_dependence_<label>_<feature>.png   (top 10 per label)
    results/metrics/shap_top_features.csv          (mean |SHAP| table per label)
"""
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
import lightgbm as lgb

from src import config


MODEL_FAMILY = os.environ.get("SHAP_MODEL", "xgb")   # "xgb" or "lgbm"
TOP_K_DEPENDENCE = 10
TOP_K_BAR = 15


# ---------- model loading ----------

def load_tree_model(label: str):
    """Return (predict-compatible model, feature_cols)."""
    if MODEL_FAMILY == "xgb":
        feat_path = config.MODELS_DIR / f"xgb_{label}.features.json"
        model_path = config.MODELS_DIR / f"xgb_{label}.json"
        feature_cols = json.loads(feat_path.read_text())
        booster = xgb.Booster()
        booster.load_model(str(model_path))
        return booster, feature_cols
    elif MODEL_FAMILY == "lgbm":
        feat_path = config.MODELS_DIR / f"lgbm_{label}.features.json"
        model_path = config.MODELS_DIR / f"lgbm_{label}.txt"
        feature_cols = json.loads(feat_path.read_text())
        booster = lgb.Booster(model_file=str(model_path))
        return booster, feature_cols
    else:
        raise ValueError(f"MODEL_FAMILY must be 'xgb' or 'lgbm', got {MODEL_FAMILY!r}")


def compute_shap(model, X: pd.DataFrame):
    """Compute TreeSHAP values for a binary classifier.

    Returns (shap_values: ndarray shape (n, p), base_value: float).
    Handles the API quirks where different versions / backends return
    either a raw array or an Explanation object.
    """
    explainer = shap.TreeExplainer(model)
    result = explainer(X)
    # New SHAP (>=0.40): returns an Explanation; .values is (n, p) for binary
    if hasattr(result, "values"):
        values = result.values
        base = result.base_values
        if values.ndim == 3:         # (n, p, classes) -> take positive class
            values = values[:, :, 1]
            base = base[:, 1] if base.ndim == 2 else base
        base_value = float(np.mean(base))
        return values, base_value
    # Very old SHAP: returns a list for classifiers
    if isinstance(result, list):
        values = result[1] if len(result) == 2 else result[0]
        base = explainer.expected_value
        if isinstance(base, (list, np.ndarray)) and len(np.ravel(base)) > 1:
            base = np.ravel(base)[1]
        return values, float(base)
    return result, float(explainer.expected_value)


# ---------- plots ----------

def plot_beeswarm(shap_values: np.ndarray, X: pd.DataFrame, out_path: Path,
                  title: str) -> None:
    plt.figure(figsize=(7.5, 7.5))
    shap.summary_plot(shap_values, X, show=False, max_display=TOP_K_BAR)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_bar(mean_abs: pd.Series, out_path: Path, title: str) -> None:
    top = mean_abs.head(TOP_K_BAR).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, max(4.5, 0.3 * len(top))))
    ax.barh(top.index, top.values, color="#1f77b4")
    ax.set_xlabel("Mean |SHAP|")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_dependence(feature: str, shap_values: np.ndarray, X: pd.DataFrame,
                    out_path: Path, title: str) -> None:
    plt.figure(figsize=(5.5, 4.5))
    shap.dependence_plot(
        feature, shap_values, X,
        interaction_index="auto", show=False,
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


# ---------- main ----------

def main() -> None:
    print(f"SHAP analysis on model family: {MODEL_FAMILY}")
    print(f"Reading {config.CLEAN_CSV} and {config.SPLITS_CSV}")
    df = pd.read_csv(config.CLEAN_CSV, dtype={"id_rssd": "int64", "year": "int16"})
    splits = pd.read_csv(config.SPLITS_CSV, dtype={"id_rssd": "int64", "year": "int16"})
    df = df.merge(splits, on=config.ID_COLS, how="inner")

    test = df.loc[df["split"] == "test"].reset_index(drop=True)
    print(f"  test rows: {len(test):,}")

    shap_dir = config.RESULTS_DIR / "shap"
    figures_dir = config.ROOT / "paper" / "figures"
    metrics_dir = config.RESULTS_DIR / "metrics"
    shap_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    top_rows = []

    for label in config.LABELS:
        print(f"\n=== {label} ===")
        model, feature_cols = load_tree_model(label)
        X = test[feature_cols].copy()

        print(f"  computing TreeSHAP on {len(X):,} rows x {len(feature_cols)} features...")
        shap_values, base_value = compute_shap(model, X)
        print(f"  base value: {base_value:.4f}   "
              f"shap shape: {shap_values.shape}")

        # Cache for symmetry test
        cache_path = shap_dir / f"shap_values_{label}.npz"
        np.savez_compressed(
            cache_path,
            values=shap_values,
            base_value=np.array([base_value]),
            X=X.to_numpy(),
            feature_cols=np.array(feature_cols),
        )
        print(f"  wrote {cache_path}")

        # Mean |SHAP| ranking
        mean_abs = (
            pd.Series(np.abs(shap_values).mean(axis=0), index=feature_cols)
            .sort_values(ascending=False)
        )
        for rank, (feat, val) in enumerate(mean_abs.items(), start=1):
            top_rows.append({"label": label, "rank": rank,
                             "feature": feat, "mean_abs_shap": float(val)})

        # Plots
        plot_beeswarm(
            shap_values, X,
            figures_dir / f"shap_beeswarm_{label}.png",
            title=f"SHAP summary — {label} ({MODEL_FAMILY.upper()})",
        )
        plot_bar(
            mean_abs,
            figures_dir / f"shap_bar_{label}.png",
            title=f"Mean |SHAP| — {label} ({MODEL_FAMILY.upper()})",
        )
        top_k = mean_abs.head(TOP_K_DEPENDENCE).index.tolist()
        for feat in top_k:
            safe = feat.replace("/", "_").replace(" ", "_")
            plot_dependence(
                feat, shap_values, X,
                figures_dir / f"shap_dependence_{label}_{safe}.png",
                title=f"{feat} — {label}",
            )
        print(f"  wrote beeswarm, bar, and {len(top_k)} dependence plots")

    pd.DataFrame(top_rows).to_csv(
        metrics_dir / "shap_top_features.csv", index=False
    )
    print(f"\nWrote {metrics_dir / 'shap_top_features.csv'}")


if __name__ == "__main__":
    main()
