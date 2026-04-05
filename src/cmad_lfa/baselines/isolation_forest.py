from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest

from cmad_lfa.models.common import ClassicalAnomalyModel


class ResidualIsolationForestBaseline(ClassicalAnomalyModel):
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.model = IsolationForest(
            n_estimators=int(cfg["n_estimators"]),
            contamination=cfg.get("contamination", "auto"),
            random_state=42,
        )

    def fit(self, train_split: Any) -> None:
        residual = _persistence_residual(train_split.context, train_split.future)
        self.model.fit(residual)

    def predict(self, split: Any) -> dict[str, Any]:
        residual = _persistence_residual(split.context, split.future)
        score = -self.model.score_samples(residual)
        zeros = np.zeros_like(score)
        return {
            "score_total": score,
            "score_pred": score,
            "score_recon": zeros,
            "score_cross": zeros,
            "labels": split.labels[:, 0],
        }


def _persistence_residual(context: np.ndarray, future: np.ndarray) -> np.ndarray:
    naive_prediction = context[:, -1, :]
    target = future[:, 0, :]
    residual = target - naive_prediction
    return residual
