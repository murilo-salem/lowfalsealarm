from __future__ import annotations

from typing import Any

from torch import Tensor, nn

from cmad_lfa.models.common import TorchAnomalyModel, WeightedScoreAggregator, mse_per_sample
from cmad_lfa.models.heads.predictive import PredictiveHead


class TemporalTransformerBaseline(TorchAnomalyModel):
    def __init__(self, feature_dim: int, cfg: dict[str, Any]) -> None:
        super().__init__()
        hidden_dim = int(cfg["hidden_dim"])
        layers = int(cfg["layers"])
        heads = int(cfg["heads"])
        dropout = float(cfg["dropout"])
        horizon = int(cfg.get("predictive_horizon", 1))
        self.input_proj = nn.Linear(feature_dim, hidden_dim)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=heads,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            ),
            num_layers=layers,
        )
        self.predictive_head = PredictiveHead(hidden_dim, feature_dim, horizon, dropout)
        self.score_aggregator = WeightedScoreAggregator({"pred": 1.0}, learnable=False)

    def compute_outputs(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        context = batch["context"].float()
        future = batch["future"].float()
        features = self.encoder(self.input_proj(context))
        prediction = self.predictive_head(features)
        pred_score = mse_per_sample(prediction, future)
        return {
            "loss": pred_score.mean(),
            "loss_pred": pred_score.mean(),
            "score_total": self.score_aggregator({"pred": pred_score}),
            "score_pred": pred_score,
            "score_recon": pred_score.new_zeros(pred_score.shape),
            "score_cross": pred_score.new_zeros(pred_score.shape),
        }

    def training_step(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return self.compute_outputs(batch)

    def inference_step(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        outputs = self.compute_outputs(batch)
        outputs["labels"] = batch["labels"][:, 0].float()
        return outputs
