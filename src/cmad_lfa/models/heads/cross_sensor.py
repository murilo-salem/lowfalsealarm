from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn


class CrossSensorHead(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        feature_groups: Sequence[Sequence[int]],
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        groups = [
            list(group) for group in feature_groups if len(group) > 0 and len(group) < feature_dim
        ]
        if not groups:
            groups = [[index] for index in range(feature_dim)]
        self.groups = groups
        self.feature_dim = feature_dim
        self.complements = [
            [index for index in range(feature_dim) if index not in group] for group in self.groups
        ]
        self.regressors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(len(complement)),
                    nn.Linear(len(complement), hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, len(group)),
                )
                for group, complement in zip(self.groups, self.complements)
            ]
        )

    def forward(self, context: Tensor) -> tuple[Tensor, Tensor]:
        prediction = context.new_zeros(context.shape)
        mask = context.new_zeros(context.shape)
        for group, complement, regressor in zip(
            self.groups, self.complements, self.regressors, strict=True
        ):
            input_slice = context[:, :, complement]
            batch_size, window_size, input_dim = input_slice.shape
            output = regressor(input_slice.reshape(batch_size * window_size, input_dim)).view(
                batch_size, window_size, len(group)
            )
            output = output.to(prediction.dtype)
            prediction[:, :, group] = output
            mask[:, :, group] = 1.0
        return prediction, mask
