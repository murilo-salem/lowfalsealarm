from __future__ import annotations

import numpy as np


def contiguous_events(labels: np.ndarray) -> list[tuple[int, int]]:
    binary = np.asarray(labels).astype(int)
    events: list[tuple[int, int]] = []
    start = None
    for index, value in enumerate(binary.tolist()):
        if value == 1 and start is None:
            start = index
        if value == 0 and start is not None:
            events.append((start, index - 1))
            start = None
    if start is not None:
        events.append((start, len(binary) - 1))
    return events


def eventwise_metrics(
    labels: np.ndarray, predictions: np.ndarray, tolerance: int
) -> dict[str, float]:
    true_events = contiguous_events(labels)
    pred_events = contiguous_events(predictions)
    if not true_events and not pred_events:
        return {
            "event_precision": 1.0,
            "event_recall": 1.0,
            "event_f1": 1.0,
            "mean_time_to_detection": 0.0,
        }

    matched_true = set()
    matched_pred = set()
    delays: list[float] = []
    for true_index, (true_start, true_end) in enumerate(true_events):
        best_pred = None
        best_delay = None
        for pred_index, (pred_start, pred_end) in enumerate(pred_events):
            if pred_end < true_start - tolerance or pred_start > true_end + tolerance:
                continue
            delay = max(0, pred_start - true_start)
            if best_delay is None or delay < best_delay:
                best_delay = delay
                best_pred = pred_index
        if best_pred is not None:
            matched_true.add(true_index)
            matched_pred.add(best_pred)
            delays.append(float(best_delay or 0))

    precision = len(matched_pred) / max(1, len(pred_events))
    recall = len(matched_true) / max(1, len(true_events))
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
        "mean_time_to_detection": float(np.mean(delays) if delays else float("nan")),
    }
