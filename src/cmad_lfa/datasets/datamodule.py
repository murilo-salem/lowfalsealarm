from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cmad_lfa.datasets.factory import build_dataset_adapter
from cmad_lfa.datasets.types import DatasetBundle, WindowedBundle
from cmad_lfa.preprocessing.windows import window_bundle


class WindowDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, split_name: str, bundle: WindowedBundle) -> None:
        self.split = bundle.splits[split_name]

    def __len__(self) -> int:
        return len(self.split.context)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "context": torch.from_numpy(np.array(self.split.context[index], copy=True)),
            "future": torch.from_numpy(np.array(self.split.future[index], copy=True)),
            "labels": torch.from_numpy(np.array(self.split.labels[index], copy=True)),
        }


@dataclass(slots=True)
class DataModule:
    cfg: dict[str, Any]
    runtime_cfg: dict[str, Any]
    dataset_bundle: DatasetBundle | None = None
    windowed_bundle: WindowedBundle | None = None

    def prepare(self) -> DataModule:
        adapter = build_dataset_adapter(self.cfg)
        self.dataset_bundle = adapter.prepare()
        self.windowed_bundle = window_bundle(
            dataset_name=self.dataset_bundle.dataset_name,
            splits=self.dataset_bundle.splits,
            feature_names=self.dataset_bundle.feature_names,
            feature_groups=self.dataset_bundle.feature_groups,
            window_size=int(self.cfg["window_size"]),
            horizon=int(self.cfg["horizon"]),
            stride=int(self.cfg["stride"]),
            metadata=self.dataset_bundle.metadata,
        )
        return self

    @property
    def feature_dim(self) -> int:
        if self.dataset_bundle is None:
            raise RuntimeError("DataModule.prepare() must be called before feature_dim.")
        return len(self.dataset_bundle.feature_names)

    @property
    def feature_groups(self) -> list[list[int]]:
        if self.dataset_bundle is None:
            raise RuntimeError("DataModule.prepare() must be called before feature_groups.")
        return self.dataset_bundle.feature_groups

    def loader(
        self, split_name: str, batch_size: int, shuffle: bool
    ) -> DataLoader[dict[str, torch.Tensor]]:
        if self.windowed_bundle is None:
            raise RuntimeError("DataModule.prepare() must be called before loader().")
        return DataLoader(
            WindowDataset(split_name, self.windowed_bundle),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=int(self.runtime_cfg.get("num_workers", 0)),
            drop_last=False,
        )
