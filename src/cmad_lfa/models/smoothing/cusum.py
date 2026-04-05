from __future__ import annotations

import numpy as np


def apply_cusum(scores: np.ndarray, threshold: float, drift: float) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    positive = np.zeros_like(values)
    flags = np.zeros_like(values, dtype=np.int64)
    for index, score in enumerate(values):
        positive[index] = max(0.0, (positive[index - 1] if index > 0 else 0.0) + score - drift)
        if positive[index] > threshold:
            flags[index] = 1
            positive[index] = 0.0
    return flags
