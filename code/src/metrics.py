"""Shared metric functions used across the pipeline."""
import numpy as np
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss,
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score,
)


def val_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "pr_auc":          average_precision_score(y_true, y_prob),
        "roc_auc":         roc_auc_score(y_true, y_prob),
        "brier":           brier_score_loss(y_true, y_prob),
        "accuracy":        accuracy_score(y_true, y_pred),
        "precision":       precision_score(y_true, y_pred, zero_division=0),
        "recall":          recall_score(y_true, y_pred, zero_division=0),
        "f1":              f1_score(y_true, y_pred, zero_division=0),
        "sensitivity@0.5": sens,
        "specificity@0.5": spec,
        "n_pos":           int(y_true.sum()),
        "n_total":         int(len(y_true)),
    }
