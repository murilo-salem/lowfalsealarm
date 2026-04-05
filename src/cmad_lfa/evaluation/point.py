from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def pointwise_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float]:
    y_true = np.asarray(labels).astype(int)
    y_score = np.asarray(scores).astype(float)
    y_pred = np.asarray(predictions).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    normal_count = max(1, int((y_true == 0).sum()))
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    metrics = {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "far": float(fp / normal_count),
        "fpr": float(fp / normal_count),
    }
    if len(np.unique(y_true)) > 1:
        metrics["pr_auc"] = float(average_precision_score(y_true, y_score))
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
    else:
        metrics["pr_auc"] = float("nan")
        metrics["roc_auc"] = float("nan")
    return metrics
