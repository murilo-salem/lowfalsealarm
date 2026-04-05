from __future__ import annotations

import numpy as np


class SplitConformalCalibrator:
    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.threshold_: float | None = None
        self.calibration_scores_: np.ndarray | None = None
        self.sorted_calibration_scores_: np.ndarray | None = None

    def fit(self, scores: np.ndarray) -> SplitConformalCalibrator:
        clean_scores = np.asarray(scores, dtype=float).reshape(-1)
        self.calibration_scores_ = clean_scores
        self.sorted_calibration_scores_ = np.sort(clean_scores)
        quantile_level = np.ceil((len(clean_scores) + 1) * (1.0 - self.alpha)) / len(clean_scores)
        quantile_level = min(1.0, max(0.0, quantile_level))
        self.threshold_ = float(np.quantile(clean_scores, quantile_level, method="higher"))
        return self

    def threshold(self) -> float:
        if self.threshold_ is None:
            raise RuntimeError("SplitConformalCalibrator.fit() must be called first.")
        return self.threshold_

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return (np.asarray(scores) > self.threshold()).astype(np.int64)

    def p_values(self, scores: np.ndarray) -> np.ndarray:
        if self.calibration_scores_ is None or self.sorted_calibration_scores_ is None:
            raise RuntimeError("SplitConformalCalibrator.fit() must be called first.")
        test = np.asarray(scores, dtype=float).reshape(-1)
        # Count values strictly below each score in the sorted calibration sample,
        # then derive how many calibration scores are greater than or equal.
        smaller = np.searchsorted(self.sorted_calibration_scores_, test, side="left")
        larger = len(self.sorted_calibration_scores_) - smaller
        return (larger + 1) / (len(self.calibration_scores_) + 1)
