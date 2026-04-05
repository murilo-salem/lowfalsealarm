from __future__ import annotations

from typing import Any

from cmad_lfa.datasets.base import BaseDatasetAdapter
from cmad_lfa.datasets.industrial import SWaTDatasetAdapter, WADIDatasetAdapter
from cmad_lfa.datasets.nasa import NasaDatasetAdapter
from cmad_lfa.datasets.synthetic import SyntheticDatasetAdapter


def build_dataset_adapter(cfg: dict[str, Any]) -> BaseDatasetAdapter:
    name = str(cfg["name"]).lower()
    if name == "synthetic":
        return SyntheticDatasetAdapter(cfg)
    if name in {"smap", "msl"}:
        return NasaDatasetAdapter(cfg)
    if name == "swat":
        return SWaTDatasetAdapter(cfg)
    if name == "wadi":
        return WADIDatasetAdapter(cfg)
    raise ValueError(f"Unsupported dataset: {cfg['name']}")
