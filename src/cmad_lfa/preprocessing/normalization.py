from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class RobustScaler:
    median_: np.ndarray | None = None
    iqr_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> RobustScaler:
        self.median_ = np.median(X, axis=0)
        q75 = np.percentile(X, 75, axis=0)
        q25 = np.percentile(X, 25, axis=0)
        iqr = q75 - q25
        iqr[iqr == 0.0] = 1.0
        self.iqr_ = iqr
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.median_ is None or self.iqr_ is None:
            raise RuntimeError("RobustScaler must be fitted before transform.")
        transformed = (X.astype(np.float64) - self.median_) / self.iqr_
        transformed = np.nan_to_num(transformed, nan=0.0, posinf=0.0, neginf=0.0)
        transformed = np.clip(transformed, -1.0e6, 1.0e6)
        return transformed.astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def state_dict(self) -> dict[str, np.ndarray]:
        if self.median_ is None or self.iqr_ is None:
            raise RuntimeError("RobustScaler is not fitted.")
        return {"median": self.median_, "iqr": self.iqr_}


@dataclass(slots=True)
class StandardScaler:
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> StandardScaler:
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0.0] = 1.0
        self.std_ = std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform.")
        transformed = (X.astype(np.float64) - self.mean_) / self.std_
        transformed = np.nan_to_num(transformed, nan=0.0, posinf=0.0, neginf=0.0)
        transformed = np.clip(transformed, -1.0e6, 1.0e6)
        return transformed.astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def build_scaler(name: str) -> RobustScaler | StandardScaler:
    normalized = name.lower()
    if normalized == "robust":
        return RobustScaler()
    if normalized == "standard":
        return StandardScaler()
    raise ValueError(f"Unsupported normalization strategy: {name}")
