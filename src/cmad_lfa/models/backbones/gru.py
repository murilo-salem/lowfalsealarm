from __future__ import annotations

from torch import Tensor, nn


class GRUBackbone(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
        )

    def forward(self, x: Tensor) -> Tensor:
        features, _ = self.gru(x)
        return features
