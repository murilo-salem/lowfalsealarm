from __future__ import annotations

from torch import Tensor, nn


class ReconstructiveHead(nn.Module):
    def __init__(self, hidden_dim: int, feature_dim: int, dropout: float) -> None:
        super().__init__()
        self.decoder = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.decoder(features)
