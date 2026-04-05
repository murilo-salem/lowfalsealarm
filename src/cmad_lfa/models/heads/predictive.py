from __future__ import annotations

from torch import Tensor, nn


class PredictiveHead(nn.Module):
    def __init__(self, hidden_dim: int, feature_dim: int, horizon: int, dropout: float) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.horizon = horizon
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon * feature_dim),
        )

    def forward(self, features: Tensor) -> Tensor:
        last_hidden = features[:, -1]
        prediction = self.head(last_hidden)
        return prediction.view(features.size(0), self.horizon, self.feature_dim)
