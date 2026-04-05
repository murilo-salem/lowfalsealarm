from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from cmad_lfa.evaluation.event import contiguous_events, eventwise_metrics
from cmad_lfa.evaluation.low_far import recall_at_far_targets, restricted_pr_auc, threshold_sweep
from cmad_lfa.evaluation.point import pointwise_metrics


def ks_distance(normal_scores: np.ndarray, anomaly_scores: np.ndarray) -> float:
    normal = np.sort(np.asarray(normal_scores, dtype=float).reshape(-1))
    anomaly = np.sort(np.asarray(anomaly_scores, dtype=float).reshape(-1))
    if len(normal) == 0 or len(anomaly) == 0:
        return 0.0
    support = np.unique(np.concatenate([normal, anomaly]))
    normal_cdf = np.searchsorted(normal, support, side="right") / len(normal)
    anomaly_cdf = np.searchsorted(anomaly, support, side="right") / len(anomaly)
    return float(np.max(np.abs(normal_cdf - anomaly_cdf)))


def overlap_coefficient(
    normal_scores: np.ndarray, anomaly_scores: np.ndarray, bins: int = 128
) -> float:
    normal = np.asarray(normal_scores, dtype=float).reshape(-1)
    anomaly = np.asarray(anomaly_scores, dtype=float).reshape(-1)
    if len(normal) == 0 or len(anomaly) == 0:
        return 0.0
    combined = np.concatenate([normal, anomaly])
    low = float(np.min(combined))
    high = float(np.max(combined))
    if high <= low:
        return 1.0
    normal_hist, edges = np.histogram(normal, bins=bins, range=(low, high), density=True)
    anomaly_hist, _ = np.histogram(anomaly, bins=edges, density=True)
    widths = np.diff(edges)
    overlap = np.minimum(normal_hist, anomaly_hist) * widths
    return float(np.clip(overlap.sum(), 0.0, 1.0))


def component_separability_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    far_targets: list[float],
    threshold_grid_points: int,
) -> dict[str, float]:
    y_true = np.asarray(labels, dtype=np.int64).reshape(-1)
    y_score = np.asarray(scores, dtype=float).reshape(-1)
    normal_scores = y_score[y_true == 0]
    anomaly_scores = y_score[y_true == 1]
    metrics = {
        "ks_distance": ks_distance(normal_scores, anomaly_scores),
        "overlap_coefficient": overlap_coefficient(normal_scores, anomaly_scores),
        "score_mean_normal": float(normal_scores.mean()) if len(normal_scores) else 0.0,
        "score_mean_anomaly": float(anomaly_scores.mean()) if len(anomaly_scores) else 0.0,
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_score))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
    sweep = threshold_sweep(y_true, y_score, threshold_grid_points)
    metrics.update(
        recall_at_far_targets(
            y_true,
            y_score,
            far_targets,
            threshold_grid_points,
            precomputed_sweep=sweep,
        )
    )
    metrics["restricted_pr_auc"] = restricted_pr_auc(sweep, max(far_targets))
    return metrics


def threshold_for_far(
    labels: np.ndarray,
    scores: np.ndarray,
    far_target: float,
    threshold_grid_points: int,
) -> float:
    sweep = threshold_sweep(labels, scores, threshold_grid_points)
    candidates = [row for row in sweep if row["far"] <= far_target]
    if not candidates:
        return float(max(sweep, key=lambda row: row["threshold"])["threshold"])
    best = max(candidates, key=lambda row: (row["recall"], -row["far"], row["threshold"]))
    return float(best["threshold"])


def event_detection_breakdown(
    labels: np.ndarray,
    scores: np.ndarray,
    far_target: float,
    threshold_grid_points: int,
    tolerance: int,
) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.int64).reshape(-1)
    y_score = np.asarray(scores, dtype=float).reshape(-1)
    threshold = threshold_for_far(y_true, y_score, far_target, threshold_grid_points)
    predictions = (y_score > threshold).astype(np.int64)
    event_metrics = eventwise_metrics(y_true, predictions, tolerance)
    true_events = contiguous_events(y_true)
    pred_events = contiguous_events(predictions)
    detected: list[dict[str, float]] = []
    missed: list[dict[str, float]] = []
    for index, (start, end) in enumerate(true_events):
        overlaps = []
        for pred_start, pred_end in pred_events:
            if pred_end < start - tolerance or pred_start > end + tolerance:
                continue
            overlaps.append((pred_start, pred_end))
        payload = {
            "event_index": float(index),
            "start": float(start),
            "end": float(end),
            "duration": float(end - start + 1),
            "mean_score": float(y_score[start : end + 1].mean()),
            "max_score": float(y_score[start : end + 1].max()),
        }
        if overlaps:
            payload["first_detection"] = float(min(pred_start for pred_start, _ in overlaps))
            detected.append(payload)
        else:
            missed.append(payload)
    false_positive_segments = []
    for pred_start, pred_end in pred_events:
        if y_true[pred_start : pred_end + 1].sum() > 0:
            continue
        false_positive_segments.append(
            {
                "start": float(pred_start),
                "end": float(pred_end),
                "duration": float(pred_end - pred_start + 1),
                "mean_score": float(y_score[pred_start : pred_end + 1].mean()),
                "max_score": float(y_score[pred_start : pred_end + 1].max()),
            }
        )
    false_positive_segments.sort(key=lambda item: (-item["duration"], -item["max_score"]))
    return {
        "threshold": threshold,
        "event_metrics": event_metrics,
        "detected_events": detected,
        "missed_events": missed,
        "false_positive_segments": false_positive_segments[:20],
    }


def matched_far_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    far_target: float,
    threshold_grid_points: int,
    tolerance: int,
) -> dict[str, float]:
    y_true = np.asarray(labels, dtype=np.int64).reshape(-1)
    y_score = np.asarray(scores, dtype=float).reshape(-1)
    threshold = threshold_for_far(y_true, y_score, far_target, threshold_grid_points)
    predictions = (y_score > threshold).astype(np.int64)
    point = pointwise_metrics(y_true, y_score, predictions)
    event = eventwise_metrics(y_true, predictions, tolerance)
    return {
        "threshold": float(threshold),
        "target_far": float(far_target),
        "empirical_far": float(point["far"]),
        "precision": float(point["precision"]),
        "recall": float(point["recall"]),
        "f1": float(point["f1"]),
        "event_precision": float(event["event_precision"]),
        "event_recall": float(event["event_recall"]),
        "event_f1": float(event["event_f1"]),
        "mean_time_to_detection": float(event["mean_time_to_detection"]),
    }
