from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from cmad_lfa.datasets.types import DatasetBundle, TimeSeriesSplit
from cmad_lfa.preprocessing.grouping import infer_feature_groups
from cmad_lfa.preprocessing.normalization import build_scaler


class BaseDatasetAdapter(ABC):
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.root_dir = Path(cfg["root_dir"])
        self.processed_dir = Path(cfg["processed_dir"])

    @abstractmethod
    def load_raw(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def clean(self, raw: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def split(
        self, cleaned: dict[str, Any]
    ) -> tuple[dict[str, TimeSeriesSplit], list[str], dict[str, Any]]:
        raise NotImplementedError

    def prepare(self) -> DatasetBundle:
        raw = self.load_raw()
        cleaned = self.clean(raw)
        splits, feature_names, metadata = self.split(cleaned)

        train_X = splits["train"].X
        scaler = build_scaler(self.cfg.get("normalization", "robust"))
        scaler.fit(train_X)
        normalized_splits = {
            split_name: TimeSeriesSplit(
                name=split.name,
                X=scaler.transform(split.X).astype(np.float32),
                y=split.y.astype(np.int64),
                timestamps=split.timestamps,
                metadata=split.metadata,
            )
            for split_name, split in splits.items()
        }
        feature_groups = infer_feature_groups(
            normalized_splits["train"].X,
            feature_names,
            strategy=self.cfg.get("feature_group_strategy", "correlation"),
            group_count=int(self.cfg.get("feature_group_count", 4)),
            metadata=metadata,
        )
        metadata = {
            **metadata,
            "scaler": scaler.state_dict(),
        }
        return DatasetBundle(
            dataset_name=str(self.cfg["name"]),
            splits=normalized_splits,
            feature_names=feature_names,
            feature_groups=feature_groups,
            metadata=metadata,
        )

    def _split_train_only_series(
        self,
        X: np.ndarray,
        timestamps: np.ndarray | None = None,
    ) -> tuple[TimeSeriesSplit, TimeSeriesSplit, TimeSeriesSplit]:
        total = len(X)
        train_ratio = float(self.cfg.get("train_ratio", 0.7))
        val_ratio = float(self.cfg.get("val_ratio", 0.1))
        calibration_ratio = float(self.cfg.get("calibration_ratio", 0.1))
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)
        calibration_end = val_end + int(total * calibration_ratio)
        zeros = np.zeros(total, dtype=np.int64)
        return (
            TimeSeriesSplit(
                "train", X[:train_end], zeros[:train_end], _slice_optional(timestamps, 0, train_end)
            ),
            TimeSeriesSplit(
                "val",
                X[train_end:val_end],
                zeros[train_end:val_end],
                _slice_optional(timestamps, train_end, val_end),
            ),
            TimeSeriesSplit(
                "calibration",
                X[val_end:calibration_end],
                zeros[val_end:calibration_end],
                _slice_optional(timestamps, val_end, calibration_end),
            ),
        )


def _slice_optional(values: np.ndarray | None, start: int, end: int) -> np.ndarray | None:
    if values is None:
        return None
    return values[start:end]
