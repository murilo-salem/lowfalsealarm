from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class TimeSeriesSplit:
    name: str
    X: np.ndarray
    y: np.ndarray
    timestamps: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.X.ndim != 2:
            raise ValueError(f"{self.name}: X must be 2-D [T, D], got {self.X.shape}")
        if self.y.ndim != 1:
            raise ValueError(f"{self.name}: y must be 1-D [T], got {self.y.shape}")
        if len(self.X) != len(self.y):
            raise ValueError(f"{self.name}: X and y length mismatch")
        if self.timestamps is not None and len(self.timestamps) != len(self.X):
            raise ValueError(f"{self.name}: timestamps length mismatch")


@dataclass(slots=True)
class DatasetBundle:
    dataset_name: str
    splits: dict[str, TimeSeriesSplit]
    feature_names: list[str]
    feature_groups: list[list[int]]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class WindowedSplit:
    name: str
    context: np.ndarray
    future: np.ndarray
    labels: np.ndarray
    future_timestamps: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.context.ndim != 3:
            raise ValueError(f"{self.name}: context must be 3-D [N, W, D]")
        if self.future.ndim != 3:
            raise ValueError(f"{self.name}: future must be 3-D [N, H, D]")
        if self.labels.ndim != 2:
            raise ValueError(f"{self.name}: labels must be 2-D [N, H]")


@dataclass(slots=True)
class WindowedBundle:
    dataset_name: str
    splits: dict[str, WindowedSplit]
    feature_names: list[str]
    feature_groups: list[list[int]]
    metadata: dict[str, Any] = field(default_factory=dict)
