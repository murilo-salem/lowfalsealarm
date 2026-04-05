from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


class MondrianConformalCalibrator:
    def __init__(self, alpha: float, n_clusters: int) -> None:
        self.alpha = alpha
        self.n_clusters = n_clusters
        self.clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        self.cluster_thresholds_: dict[int, float] = {}
        self.cluster_scores_: dict[int, np.ndarray] = {}

    def fit(self, features: np.ndarray, scores: np.ndarray) -> MondrianConformalCalibrator:
        labels = self.clusterer.fit_predict(features)
        for cluster_id in np.unique(labels):
            cluster_scores = np.asarray(scores)[labels == cluster_id]
            self.cluster_scores_[int(cluster_id)] = cluster_scores
            self.cluster_thresholds_[int(cluster_id)] = float(
                np.quantile(cluster_scores, 1.0 - self.alpha, method="higher")
            )
        return self

    def predict(self, features: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        labels = self.clusterer.predict(features)
        thresholds = np.asarray([self.cluster_thresholds_[int(label)] for label in labels])
        flags = (np.asarray(scores) > thresholds).astype(np.int64)
        return flags, thresholds
