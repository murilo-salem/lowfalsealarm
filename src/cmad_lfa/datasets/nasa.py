from __future__ import annotations

from typing import Any

import numpy as np

from cmad_lfa.datasets.base import BaseDatasetAdapter
from cmad_lfa.datasets.types import TimeSeriesSplit


class NasaDatasetAdapter(BaseDatasetAdapter):
    def load_raw(self) -> dict[str, Any]:
        dataset_name = str(self.cfg["name"])
        train_path = self.root_dir / f"{dataset_name}_train.npy"
        test_path = self.root_dir / f"{dataset_name}_test.npy"
        label_path = self.root_dir / f"{dataset_name}_test_label.npy"
        if not train_path.exists() or not test_path.exists() or not label_path.exists():
            available = sorted(str(path.name) for path in self.root_dir.glob("*"))
            raise FileNotFoundError(
                f"Expected {train_path.name}, {test_path.name}, and {label_path.name} under {self.root_dir}. "
                f"Available files: {available}"
            )
        return {
            "train": np.load(train_path),
            "test": np.load(test_path),
            "labels": np.load(label_path),
        }

    def clean(self, raw: dict[str, Any]) -> dict[str, Any]:
        train = _ensure_2d(np.asarray(raw["train"], dtype=np.float32))
        test = _ensure_2d(np.asarray(raw["test"], dtype=np.float32))
        labels = np.asarray(raw["labels"])
        if labels.ndim > 1:
            labels = labels.max(axis=-1)
        labels = labels.astype(np.int64).reshape(-1)
        labels = (labels > 0).astype(np.int64)
        if len(test) != len(labels):
            raise ValueError("NASA test and label lengths do not match.")
        return {"train": train, "test": test, "labels": labels}

    def split(
        self, cleaned: dict[str, Any]
    ) -> tuple[dict[str, TimeSeriesSplit], list[str], dict[str, Any]]:
        train_X = cleaned["train"]
        test_X = cleaned["test"]
        test_y = cleaned["labels"]
        timestamps_train = np.arange(len(train_X))
        timestamps_test = np.arange(len(test_X))
        train, val, calibration = self._split_train_only_series(train_X, timestamps_train)
        test = TimeSeriesSplit(
            name="test",
            X=test_X,
            y=test_y,
            timestamps=timestamps_test,
        )
        feature_names = [f"channel_{index:03d}" for index in range(train_X.shape[1])]
        metadata = {
            "source": "nasa",
            "raw_dir": str(self.root_dir),
            "train_shape": train_X.shape,
            "test_shape": test_X.shape,
        }
        return (
            {
                "train": train,
                "val": val,
                "calibration": calibration,
                "test": test,
            },
            feature_names,
            metadata,
        )


def _ensure_2d(array: np.ndarray) -> np.ndarray:
    if array.ndim == 1:
        return array[:, None]
    if array.ndim != 2:
        raise ValueError(f"Expected 2-D array, got shape {array.shape}")
    return array
