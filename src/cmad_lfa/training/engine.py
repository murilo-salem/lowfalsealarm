from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cmad_lfa.models.common import ClassicalAnomalyModel, TorchAnomalyModel
from cmad_lfa.training.early_stopping import EarlyStopping
from cmad_lfa.training.logger import ExperimentLogger
from cmad_lfa.utils.io import ensure_dir, save_json


@dataclass(slots=True)
class TrainingArtifacts:
    output_dir: Path
    best_checkpoint: Path | None
    history: list[dict[str, float]]


class Trainer:
    def __init__(
        self,
        train_cfg: dict[str, Any],
        runtime_cfg: dict[str, Any],
        output_dir: str | Path,
        config: dict[str, Any],
    ) -> None:
        self.train_cfg = train_cfg
        self.runtime_cfg = runtime_cfg
        self.output_dir = ensure_dir(output_dir)
        self.logger = ExperimentLogger(self.output_dir, config)

    def fit(self, model: Any, datamodule: Any) -> TrainingArtifacts:
        if isinstance(model, ClassicalAnomalyModel):
            return self._fit_classical(model, datamodule)
        if isinstance(model, nn.Module):
            return self._fit_torch(model, datamodule)
        raise TypeError(f"Unsupported model type: {type(model)}")

    def _fit_classical(self, model: ClassicalAnomalyModel, datamodule: Any) -> TrainingArtifacts:
        if datamodule.windowed_bundle is None:
            raise RuntimeError("DataModule.prepare() must be called before training.")
        train_split = datamodule.windowed_bundle.splits["train"]
        model.fit(train_split)
        checkpoint_path = self.output_dir / "best_model.pkl"
        with checkpoint_path.open("wb") as handle:
            pickle.dump(model, handle)
        self.logger.log_metrics(0, "train", {"loss": 0.0})
        return TrainingArtifacts(self.output_dir, checkpoint_path, [{"loss": 0.0}])

    def _fit_torch(self, model: TorchAnomalyModel, datamodule: Any) -> TrainingArtifacts:
        device = torch.device(str(self.runtime_cfg.get("device", "cpu")))
        model.to(device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(self.train_cfg["learning_rate"]),
            weight_decay=float(self.train_cfg.get("weight_decay", 0.0)),
        )
        use_amp = bool(self.train_cfg.get("mixed_precision", False)) and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        early_stopping = EarlyStopping(int(self.train_cfg.get("early_stopping_patience", 5)))
        history: list[dict[str, float]] = []
        checkpoint_path = self.output_dir / "best_model.pt"

        train_loader = datamodule.loader("train", int(self.train_cfg["batch_size"]), shuffle=True)
        val_loader = datamodule.loader("val", int(self.train_cfg["batch_size"]), shuffle=False)
        for epoch in range(int(self.train_cfg["epochs"])):
            model.train()
            train_metrics = _run_epoch(
                model,
                train_loader,
                optimizer=optimizer,
                device=device,
                scaler=scaler,
                clip_norm=float(self.train_cfg.get("gradient_clip_norm", 0.0)),
                training=True,
            )
            model.eval()
            with torch.no_grad():
                val_metrics = _run_epoch(
                    model,
                    val_loader,
                    optimizer=None,
                    device=device,
                    scaler=scaler,
                    clip_norm=0.0,
                    training=False,
                )
            self.logger.log_metrics(epoch, "train", train_metrics)
            self.logger.log_metrics(epoch, "val", val_metrics)
            history.append(
                {f"train_{key}": value for key, value in train_metrics.items()}
                | {f"val_{key}": value for key, value in val_metrics.items()}
            )

            improved = early_stopping.step(val_metrics["loss"])
            if improved:
                torch.save(model.state_dict(), checkpoint_path)
            if bool(self.train_cfg.get("save_every_epoch", False)):
                torch.save(model.state_dict(), self.output_dir / f"epoch_{epoch:03d}.pt")
            if early_stopping.should_stop:
                break

        save_json(self.output_dir / "history.json", {"epochs": history})
        return TrainingArtifacts(
            self.output_dir, checkpoint_path if checkpoint_path.exists() else None, history
        )


def load_trained_model(model: Any, checkpoint_path: str | Path) -> Any:
    path = Path(checkpoint_path)
    if isinstance(model, ClassicalAnomalyModel):
        with path.open("rb") as handle:
            return pickle.load(handle)
    if isinstance(model, nn.Module):
        state = torch.load(path, map_location="cpu")
        model.load_state_dict(state)
        return model
    raise TypeError(f"Unsupported model type: {type(model)}")


def _run_epoch(
    model: TorchAnomalyModel,
    loader: Any,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    clip_norm: float,
    training: bool,
) -> dict[str, float]:
    totals: dict[str, float] = {}
    count = 0
    for batch in loader:
        batch = model.to_device(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                outputs = model.training_step(batch)
            scaler.scale(outputs["loss"]).backward()
            if clip_norm > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model.training_step(batch)
        batch_size = batch["context"].shape[0]
        count += batch_size
        for key, value in outputs.items():
            if value.ndim == 0:
                totals[key] = totals.get(key, 0.0) + float(value.item()) * batch_size
    if count == 0:
        raise RuntimeError("Loader produced zero batches.")
    return {key: value / count for key, value in totals.items()}
