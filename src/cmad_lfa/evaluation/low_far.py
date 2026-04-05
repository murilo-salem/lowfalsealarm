from __future__ import annotations

import numpy as np


def threshold_sweep(
    labels: np.ndarray,
    scores: np.ndarray,
    num_points: int,
) -> list[dict[str, float]]:
    y_true = np.asarray(labels, dtype=np.int64).reshape(-1)
    score_values = np.asarray(scores, dtype=float).reshape(-1)
    percentiles = np.linspace(0.0, 1.0, num_points)
    thresholds = np.unique(np.quantile(score_values, percentiles))
    order = np.argsort(score_values)
    sorted_scores = score_values[order]
    sorted_labels = y_true[order]
    prefix_positives = np.concatenate(([0], np.cumsum(sorted_labels, dtype=np.int64)))
    total_count = len(sorted_scores)
    total_positives = int(prefix_positives[-1])
    total_negatives = max(1, total_count - total_positives)
    results = []
    for threshold in thresholds:
        split_idx = int(np.searchsorted(sorted_scores, threshold, side="right"))
        predicted_positive = total_count - split_idx
        tp = int(total_positives - prefix_positives[split_idx])
        fp = int(predicted_positive - tp)
        precision = float(tp / predicted_positive) if predicted_positive > 0 else 0.0
        recall = float(tp / total_positives) if total_positives > 0 else 0.0
        f1 = float(
            (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        )
        far = float(fp / total_negatives)
        results.append(
            {
                "threshold": float(threshold),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "far": far,
                "fpr": far,
            }
        )
    return results


def recall_at_far_targets(
    labels: np.ndarray,
    scores: np.ndarray,
    far_targets: list[float],
    num_points: int,
    precomputed_sweep: list[dict[str, float]] | None = None,
) -> dict[str, float]:
    sweep = (
        precomputed_sweep
        if precomputed_sweep is not None
        else threshold_sweep(labels, scores, num_points)
    )
    result: dict[str, float] = {}
    for target in far_targets:
        candidates = [entry for entry in sweep if entry["far"] <= target]
        best = max(candidates, key=lambda item: item["recall"], default=None)
        result[f"recall_at_far_{target:g}"] = float(best["recall"]) if best is not None else 0.0
    return result


def restricted_pr_auc(sweep: list[dict[str, float]], far_max: float) -> float:
    filtered = [entry for entry in sweep if entry["far"] <= far_max]
    if len(filtered) < 2:
        return 0.0
    recalls = np.asarray([entry["recall"] for entry in filtered])
    precisions = np.asarray([entry["precision"] for entry in filtered])
    order = np.argsort(recalls)
    return float(np.trapezoid(precisions[order], recalls[order]))
