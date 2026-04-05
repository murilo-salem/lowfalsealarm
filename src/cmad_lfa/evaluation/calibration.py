from __future__ import annotations

import numpy as np


def expected_calibration_error(
    labels: np.ndarray, anomaly_probs: np.ndarray, bins: int = 10
) -> float:
    y_true = np.asarray(labels).astype(int)
    probs = np.asarray(anomaly_probs).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y_true)
    error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        if upper == 1.0:
            mask = (probs >= lower) & (probs <= upper)
        else:
            mask = (probs >= lower) & (probs < upper)
        if mask.sum() == 0:
            continue
        confidence = probs[mask].mean()
        accuracy = y_true[mask].mean()
        error += (mask.sum() / total) * abs(confidence - accuracy)
    return float(error)


def reliability_diagram(
    labels: np.ndarray, anomaly_probs: np.ndarray, bins: int = 10
) -> list[dict[str, float]]:
    y_true = np.asarray(labels).astype(int)
    probs = np.asarray(anomaly_probs).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        if upper == 1.0:
            mask = (probs >= lower) & (probs <= upper)
        else:
            mask = (probs >= lower) & (probs < upper)
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin_start": float(lower),
                "bin_end": float(upper),
                "count": int(mask.sum()),
                "confidence": float(probs[mask].mean()),
                "accuracy": float(y_true[mask].mean()),
            }
        )
    return rows


def coverage_gap(labels: np.ndarray, predictions: np.ndarray, alpha: float) -> float:
    normal_mask = np.asarray(labels) == 0
    if normal_mask.sum() == 0:
        return 0.0
    observed_far = np.asarray(predictions)[normal_mask].mean()
    return float(observed_far - alpha)
