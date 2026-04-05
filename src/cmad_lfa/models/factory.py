from __future__ import annotations

from typing import Any

from cmad_lfa.baselines.autoencoder import TemporalAutoencoderBaseline
from cmad_lfa.baselines.gru_forecaster import GRUForecastBaseline
from cmad_lfa.baselines.isolation_forest import ResidualIsolationForestBaseline
from cmad_lfa.baselines.transformer import TemporalTransformerBaseline
from cmad_lfa.baselines.vae import TemporalVAEBaseline
from cmad_lfa.models.cmad import CMADLFA


def build_model(
    model_cfg: dict[str, Any],
    feature_dim: int,
    feature_groups: list[list[int]],
    window_size: int,
) -> Any:
    name = str(model_cfg["name"]).lower()
    if name == "cmad_lfa":
        return CMADLFA(feature_dim, feature_groups, model_cfg)
    if name == "gru_forecaster":
        return GRUForecastBaseline(feature_dim, model_cfg)
    if name == "temporal_autoencoder":
        return TemporalAutoencoderBaseline(feature_dim, model_cfg)
    if name == "temporal_vae":
        return TemporalVAEBaseline(feature_dim, window_size, model_cfg)
    if name == "temporal_transformer":
        return TemporalTransformerBaseline(feature_dim, model_cfg)
    if name == "residual_iforest":
        return ResidualIsolationForestBaseline(model_cfg)
    raise ValueError(f"Unsupported model: {model_cfg['name']}")
