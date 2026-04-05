from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class ScoredSplit:
    labels: np.ndarray
    score_total: np.ndarray
    score_pred: np.ndarray
    score_recon: np.ndarray
    score_cross: np.ndarray
    features: np.ndarray
