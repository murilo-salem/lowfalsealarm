from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cmad_lfa.utils.io import ensure_dir, save_json

try:
    import mlflow
except Exception:  # pragma: no cover - optional dependency at runtime
    mlflow = None


@dataclass(slots=True)
class ExperimentLogger:
    output_dir: str | Path
    config: dict[str, Any]
    metrics_path: Path = field(init=False)
    artifacts_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        root = ensure_dir(self.output_dir)
        self.metrics_path = root / "metrics.jsonl"
        self.artifacts_dir = ensure_dir(root / "artifacts")
        self.metrics_path.write_text("", encoding="utf-8")
        save_json(root / "config.json", self.config)

    def log_metrics(self, step: int, split: str, metrics: dict[str, float]) -> None:
        record = {"step": step, "split": split, **metrics}
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if mlflow is not None:
            for key, value in metrics.items():
                mlflow.log_metric(f"{split}.{key}", value, step=step)

    def log_artifact(self, path: str | Path) -> None:
        if mlflow is not None:
            mlflow.log_artifact(str(path), artifact_path="artifacts")
