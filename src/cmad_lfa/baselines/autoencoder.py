from __future__ import annotations

from typing import Any

from torch import Tensor

from cmad_lfa.models.backbones.gru import GRUBackbone
from cmad_lfa.models.common import TorchAnomalyModel, WeightedScoreAggregator, mse_per_sample
from cmad_lfa.models.heads.reconstructive import ReconstructiveHead


class TemporalAutoencoderBaseline(TorchAnomalyModel):
    def __init__(self, feature_dim: int, cfg: dict[str, Any]) -> None:
        super().__init__()
        hidden_dim = int(cfg["hidden_dim"])
        dropout = float(cfg["dropout"])
        self.encoder = GRUBackbone(feature_dim, hidden_dim, layers=2, dropout=dropout)
        self.decoder = ReconstructiveHead(hidden_dim, feature_dim, dropout)
        self.score_aggregator = WeightedScoreAggregator({"recon": 1.0}, learnable=False)

    def compute_outputs(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        context = batch["context"].float()
        reconstruction = self.decoder(self.encoder(context))
        recon_score = mse_per_sample(reconstruction, context)
        return {
            "loss": recon_score.mean(),
            "loss_pred": recon_score.new_tensor(0.0),
            "loss_recon": recon_score.mean(),
            "score_total": self.score_aggregator({"recon": recon_score}),
            "score_pred": recon_score.new_zeros(recon_score.shape),
            "score_recon": recon_score,
            "score_cross": recon_score.new_zeros(recon_score.shape),
        }

    def training_step(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return self.compute_outputs(batch)

    def inference_step(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        outputs = self.compute_outputs(batch)
        outputs["labels"] = batch["labels"][:, 0].float()
        return outputs
