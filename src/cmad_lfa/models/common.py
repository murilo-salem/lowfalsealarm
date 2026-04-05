from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import Tensor, nn


def mse_per_sample(prediction: Tensor, target: Tensor) -> Tensor:
    return (prediction - target).pow(2).mean(dim=tuple(range(1, prediction.ndim)))


class WeightedScoreAggregator(nn.Module):
    def __init__(self, weights: dict[str, float], learnable: bool) -> None:
        super().__init__()
        keys = sorted(weights)
        self.keys = keys
        values = torch.tensor([weights[key] for key in keys], dtype=torch.float32)
        if learnable:
            self.logits = nn.Parameter(values.log())
        else:
            self.register_buffer("fixed_weights", values)
            self.logits = None

    def normalized_weights(self) -> Tensor:
        if self.logits is not None:
            positive = torch.nn.functional.softplus(self.logits)
        else:
            positive = self.fixed_weights
        return positive / positive.sum()

    def forward(self, components: dict[str, Tensor]) -> Tensor:
        weights = self.normalized_weights()
        total = None
        for index, key in enumerate(self.keys):
            value = components[key]
            weighted = value * weights[index]
            total = weighted if total is None else total + weighted
        if total is None:
            raise RuntimeError("No score components provided.")
        return total


class TorchAnomalyModel(nn.Module, ABC):
    is_torch_model = True

    @abstractmethod
    def training_step(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        raise NotImplementedError

    @abstractmethod
    def inference_step(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        raise NotImplementedError

    def to_device(self, batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
        return {key: value.to(device) for key, value in batch.items()}


class ClassicalAnomalyModel(ABC):
    is_torch_model = False

    @abstractmethod
    def fit(self, train_split: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict(self, split: Any) -> dict[str, Any]:
        raise NotImplementedError
