from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from cmad_lfa.models.common import TorchAnomalyModel, WeightedScoreAggregator, mse_per_sample


class TemporalVAEBaseline(TorchAnomalyModel):
    def __init__(self, feature_dim: int, window_size: int, cfg: dict[str, Any]) -> None:
        super().__init__()
        hidden_dim = int(cfg["hidden_dim"])
        latent_dim = int(cfg["latent_dim"])
        dropout = float(cfg["dropout"])
        self.beta = float(cfg["beta"])
        flat_dim = feature_dim * window_size
        self.encoder = nn.Sequential(
            nn.Linear(flat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, flat_dim),
        )
        self.feature_dim = feature_dim
        self.window_size = window_size
        self.score_aggregator = WeightedScoreAggregator({"recon": 1.0}, learnable=False)

    def _sample(self, mu: Tensor, logvar: Tensor) -> Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def compute_outputs(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        context = batch["context"].float()
        flat = context.flatten(start_dim=1)
        encoded = self.encoder(flat)
        mu = self.mu(encoded)
        logvar = self.logvar(encoded)
        latent = self._sample(mu, logvar)
        reconstruction = self.decoder(latent).view(-1, self.window_size, self.feature_dim)
        recon_score = mse_per_sample(reconstruction, context)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=1)
        total_score = recon_score + self.beta * kl
        loss = total_score.mean()
        return {
            "loss": loss,
            "loss_pred": loss.new_tensor(0.0),
            "loss_recon": recon_score.mean(),
            "loss_kl": kl.mean(),
            "score_total": total_score,
            "score_pred": total_score.new_zeros(total_score.shape),
            "score_recon": recon_score,
            "score_cross": total_score.new_zeros(total_score.shape),
        }

    def training_step(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return self.compute_outputs(batch)

    def inference_step(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        outputs = self.compute_outputs(batch)
        outputs["labels"] = batch["labels"][:, 0].float()
        return outputs
