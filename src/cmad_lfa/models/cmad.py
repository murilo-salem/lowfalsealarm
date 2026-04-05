from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from cmad_lfa.models.backbones.gru import GRUBackbone
from cmad_lfa.models.backbones.tcn import TCNBackbone
from cmad_lfa.models.common import TorchAnomalyModel, WeightedScoreAggregator, mse_per_sample
from cmad_lfa.models.heads.cross_sensor import CrossSensorHead
from cmad_lfa.models.heads.predictive import PredictiveHead
from cmad_lfa.models.heads.reconstructive import ReconstructiveHead


class CMADLFA(TorchAnomalyModel):
    def __init__(
        self,
        feature_dim: int,
        feature_groups: list[list[int]],
        cfg: dict[str, Any],
    ) -> None:
        super().__init__()
        hidden_dim = int(cfg["hidden_dim"])
        dropout = float(cfg["dropout"])
        backbone_name = str(cfg["backbone"]).lower()
        if backbone_name == "tcn":
            self.backbone = TCNBackbone(
                input_dim=feature_dim,
                hidden_dim=hidden_dim,
                levels=int(cfg["tcn"]["levels"]),
                kernel_size=int(cfg["tcn"]["kernel_size"]),
                dropout=dropout,
            )
        elif backbone_name == "gru":
            self.backbone = GRUBackbone(
                input_dim=feature_dim,
                hidden_dim=hidden_dim,
                layers=int(cfg["gru"]["layers"]),
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unsupported backbone: {cfg['backbone']}")

        horizon = int(cfg["predictive_horizon"])
        self.predictive_head = PredictiveHead(hidden_dim, feature_dim, horizon, dropout)
        self.reconstructive_head = ReconstructiveHead(hidden_dim, feature_dim, dropout)
        self.cross_sensor_head = CrossSensorHead(
            feature_dim=feature_dim,
            feature_groups=feature_groups,
            hidden_dim=int(cfg["cross_sensor"]["hidden_dim"]),
            dropout=dropout,
        )
        self.score_aggregator = WeightedScoreAggregator(
            weights={key: float(value) for key, value in cfg["score_weights"].items()},
            learnable=bool(cfg.get("learnable_score_weights", False)),
        )
        self.loss_weights = {key: float(value) for key, value in cfg["loss_weights"].items()}
        self.score_weights = {key: float(value) for key, value in cfg["score_weights"].items()}
        self.predictive_enabled = _component_enabled("pred", self.score_weights, self.loss_weights)
        self.reconstructive_enabled = _component_enabled(
            "recon", self.score_weights, self.loss_weights
        )
        self.cross_enabled = _component_enabled("cross", self.score_weights, self.loss_weights)

    def forward_features(self, context: Tensor) -> Tensor:
        return self.backbone(context)

    def compute_outputs(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        context = batch["context"].float()
        future = batch["future"].float()
        features = self.forward_features(context)
        batch_size = context.shape[0]
        zeros = context.new_zeros(batch_size)

        if self.predictive_enabled:
            prediction = self.predictive_head(features)
            pred_score = mse_per_sample(prediction, future)
        else:
            pred_score = zeros

        if self.reconstructive_enabled:
            reconstruction = self.reconstructive_head(features)
            recon_score = mse_per_sample(reconstruction, context)
        else:
            recon_score = zeros

        if self.cross_enabled:
            cross_prediction, cross_mask = self.cross_sensor_head(context)
            cross_error = (cross_prediction - context).pow(2) * cross_mask
            cross_score = cross_error.sum(dim=(1, 2)) / cross_mask.sum(dim=(1, 2)).clamp_min(1.0)
        else:
            cross_score = zeros

        total_score = self.score_aggregator(
            {
                "cross": cross_score,
                "pred": pred_score,
                "recon": recon_score,
            }
        )

        pred_loss = pred_score.mean()
        recon_loss = recon_score.mean()
        cross_loss = cross_score.mean()
        total_loss = (
            self.loss_weights["pred"] * pred_loss
            + self.loss_weights["recon"] * recon_loss
            + self.loss_weights["cross"] * cross_loss
        )

        return {
            "loss": total_loss,
            "loss_pred": pred_loss,
            "loss_recon": recon_loss,
            "loss_cross": cross_loss,
            "score_total": total_score,
            "score_pred": pred_score,
            "score_recon": recon_score,
            "score_cross": cross_score,
        }

    def training_step(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return self.compute_outputs(batch)

    def inference_step(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        with torch.no_grad():
            outputs = self.compute_outputs(batch)
            outputs["labels"] = batch["labels"][:, 0].float()
            return outputs


def _component_enabled(
    key: str, score_weights: dict[str, float], loss_weights: dict[str, float]
) -> bool:
    return float(score_weights.get(key, 0.0)) > 0.0 or float(loss_weights.get(key, 0.0)) > 0.0
