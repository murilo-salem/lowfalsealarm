from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def to_plain_dict(cfg: DictConfig) -> dict[str, Any]:
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def run_output_dir(config: dict[str, Any]) -> Path:
    return project_root() / Path(config["experiment"]["output_dir"])
