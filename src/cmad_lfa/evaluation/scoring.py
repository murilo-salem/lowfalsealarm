from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from cmad_lfa.evaluation.types import ScoredSplit
from cmad_lfa.models.common import ClassicalAnomalyModel, TorchAnomalyModel


@dataclass(slots=True)
class RobustScoreNormalizer:
    medians: dict[str, float]
    mads: dict[str, float]

    @classmethod
    def fit(cls, split: ScoredSplit) -> RobustScoreNormalizer:
        medians: dict[str, float] = {}
        mads: dict[str, float] = {}
        for key in ["score_pred", "score_recon", "score_cross"]:
            values = getattr(split, key)
            med = float(np.median(values))
            mad = float(np.median(np.abs(values - med)))
            medians[key] = med
            mads[key] = mad if mad > 0 else 1.0
        return cls(medians, mads)

    def transform(self, split: ScoredSplit) -> ScoredSplit:
        return ScoredSplit(
            labels=split.labels,
            score_total=split.score_total,
            score_pred=(split.score_pred - self.medians["score_pred"]) / self.mads["score_pred"],
            score_recon=(split.score_recon - self.medians["score_recon"])
            / self.mads["score_recon"],
            score_cross=(split.score_cross - self.medians["score_cross"])
            / self.mads["score_cross"],
            features=split.features,
        )


def collect_split_scores(
    model: Any,
    datamodule: Any,
    split_name: str,
    batch_size: int,
    device_name: str,
    label_reduction: str = "first",
    channel_dropout_rate: float = 0.0,
    dropout_seed: int = 0,
) -> ScoredSplit:
    if datamodule.windowed_bundle is None:
        raise RuntimeError("DataModule.prepare() must be called before scoring.")
    split = datamodule.windowed_bundle.splits[split_name]
    if isinstance(model, ClassicalAnomalyModel):
        features = split.context.mean(axis=1)
        outputs = model.predict(split)
        return _to_scored_split(outputs, features)
    if isinstance(model, TorchAnomalyModel):
        device = torch.device(device_name)
        model.to(device)
        model.eval()
        loader = datamodule.loader(split_name, batch_size, shuffle=False)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(dropout_seed))
        chunks: dict[str, list[np.ndarray]] = {
            "score_total": [],
            "score_pred": [],
            "score_recon": [],
            "score_cross": [],
            "labels": [],
            "features": [],
        }
        with torch.no_grad():
            for batch in loader:
                if channel_dropout_rate > 0.0:
                    batch = _apply_context_channel_dropout(batch, channel_dropout_rate, generator)
                batch = model.to_device(batch, device)
                outputs = model.inference_step(batch)
                chunks["score_total"].append(outputs["score_total"].detach().cpu().numpy())
                chunks["score_pred"].append(outputs["score_pred"].detach().cpu().numpy())
                chunks["score_recon"].append(outputs["score_recon"].detach().cpu().numpy())
                chunks["score_cross"].append(outputs["score_cross"].detach().cpu().numpy())
                chunks["labels"].append(
                    _reduce_labels(batch["labels"], label_reduction).detach().cpu().numpy()
                )
                chunks["features"].append(batch["context"].mean(dim=1).detach().cpu().numpy())
        return ScoredSplit(
            labels=np.concatenate(chunks["labels"]).astype(np.int64),
            score_total=np.concatenate(chunks["score_total"]).astype(float),
            score_pred=np.concatenate(chunks["score_pred"]).astype(float),
            score_recon=np.concatenate(chunks["score_recon"]).astype(float),
            score_cross=np.concatenate(chunks["score_cross"]).astype(float),
            features=np.concatenate(chunks["features"]).astype(float),
        )
    raise TypeError(f"Unsupported model type: {type(model)}")


def recompute_total_score(
    split: ScoredSplit,
    weights: dict[str, float],
) -> np.ndarray:
    total = np.zeros_like(split.score_total, dtype=float)
    weight_sum = sum(float(value) for value in weights.values()) or 1.0
    total += float(weights.get("pred", 0.0)) * split.score_pred
    total += float(weights.get("recon", 0.0)) * split.score_recon
    total += float(weights.get("cross", 0.0)) * split.score_cross
    return total / weight_sum


def resolve_score_weights(model_cfg: dict[str, Any]) -> dict[str, float]:
    if "score_weights" in model_cfg:
        return {key: float(value) for key, value in model_cfg["score_weights"].items()}
    name = str(model_cfg["name"]).lower()
    if name in {"gru_forecaster", "temporal_transformer", "residual_iforest"}:
        return {"pred": 1.0, "recon": 0.0, "cross": 0.0}
    return {"pred": 0.0, "recon": 1.0, "cross": 0.0}


def _to_scored_split(outputs: dict[str, Any], features: np.ndarray) -> ScoredSplit:
    return ScoredSplit(
        labels=np.asarray(outputs["labels"]).astype(np.int64),
        score_total=np.asarray(outputs["score_total"]).astype(float),
        score_pred=np.asarray(outputs["score_pred"]).astype(float),
        score_recon=np.asarray(outputs["score_recon"]).astype(float),
        score_cross=np.asarray(outputs["score_cross"]).astype(float),
        features=features.astype(float),
    )


def _reduce_labels(labels: torch.Tensor, mode: str) -> torch.Tensor:
    normalized = str(mode).lower()
    if normalized == "first":
        return labels[:, 0].float()
    if normalized == "last":
        return labels[:, -1].float()
    if normalized in {"any", "max"}:
        return labels.max(dim=1).values.float()
    raise ValueError(f"Unsupported label reduction mode: {mode}")


def _apply_context_channel_dropout(
    batch: dict[str, torch.Tensor],
    dropout_rate: float,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    context = batch["context"]
    batch_size, _, feature_dim = context.shape
    keep_mask = torch.rand(
        (batch_size, feature_dim), generator=generator, dtype=torch.float32
    ) > float(dropout_rate)
    dropped_all = ~keep_mask.any(dim=1)
    if dropped_all.any():
        fallback_indices = torch.randint(
            low=0,
            high=feature_dim,
            size=(int(dropped_all.sum().item()),),
            generator=generator,
        )
        keep_mask[dropped_all] = False
        keep_mask[dropped_all, fallback_indices] = True
    expanded_mask = keep_mask.unsqueeze(1).to(context.dtype)
    return {
        **batch,
        "context": context * expanded_mask,
    }
