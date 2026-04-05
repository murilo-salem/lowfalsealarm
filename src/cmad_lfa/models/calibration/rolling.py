from __future__ import annotations

from collections import deque

import numpy as np


class RollingConformalCalibrator:
    def __init__(self, alpha: float, window_size: int) -> None:
        self.alpha = alpha
        self.window_size = window_size
        self.buffer: deque[float] = deque(maxlen=window_size)

    def fit(self, scores: np.ndarray) -> RollingConformalCalibrator:
        for score in np.asarray(scores).reshape(-1).tolist():
            self.buffer.append(float(score))
        return self

    def calibrate_sequence(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        thresholds = []
        p_values = []
        flags = []
        for score in np.asarray(scores).reshape(-1).tolist():
            buffer_values = np.asarray(self.buffer, dtype=float)
            threshold = float(np.quantile(buffer_values, 1.0 - self.alpha, method="higher"))
            p_value = float(((buffer_values >= score).sum() + 1) / (len(buffer_values) + 1))
            flag = int(score > threshold)
            thresholds.append(threshold)
            p_values.append(p_value)
            flags.append(flag)
            self.buffer.append(float(score))
        return np.asarray(flags), np.asarray(thresholds), np.asarray(p_values)
