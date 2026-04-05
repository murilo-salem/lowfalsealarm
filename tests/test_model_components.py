from __future__ import annotations

from cmad_lfa.datasets import DataModule
from cmad_lfa.models import build_model


def _prepared_datamodule() -> DataModule:
    data_cfg = {
        "name": "synthetic",
        "root_dir": "data/raw/synthetic",
        "processed_dir": "data/processed/synthetic",
        "window_size": 24,
        "horizon": 1,
        "stride": 4,
        "train_ratio": 0.6,
        "val_ratio": 0.2,
        "calibration_ratio": 0.1,
        "test_ratio": 0.1,
        "normalization": "robust",
        "feature_group_strategy": "correlation",
        "feature_group_count": 3,
        "synthetic": {
            "num_series": 1,
            "series_length": 600,
            "num_features": 5,
            "anomaly_fraction": 0.04,
            "seed": 321,
        },
    }
    return DataModule(data_cfg, {"device": "cpu", "num_workers": 0}).prepare()


def test_cmad_training_step_produces_scores() -> None:
    datamodule = _prepared_datamodule()
    model_cfg = {
        "name": "cmad_lfa",
        "backbone": "tcn",
        "hidden_dim": 32,
        "dropout": 0.1,
        "predictive_horizon": 1,
        "score_weights": {"pred": 1.0, "recon": 1.0, "cross": 1.0},
        "learnable_score_weights": False,
        "loss_weights": {"pred": 1.0, "recon": 1.0, "cross": 0.5},
        "tcn": {"levels": 2, "kernel_size": 3},
        "gru": {"layers": 1},
        "cross_sensor": {"hidden_dim": 16},
    }
    model = build_model(model_cfg, datamodule.feature_dim, datamodule.feature_groups, 24)
    loader = datamodule.loader("train", batch_size=8, shuffle=False)
    batch = next(iter(loader))
    outputs = model.training_step(batch)
    assert outputs["loss"].item() >= 0
    assert outputs["score_total"].shape[0] == batch["context"].shape[0]


def test_cmad_skips_disabled_components_cleanly() -> None:
    datamodule = _prepared_datamodule()
    model_cfg = {
        "name": "cmad_lfa",
        "backbone": "tcn",
        "hidden_dim": 32,
        "dropout": 0.1,
        "predictive_horizon": 1,
        "score_weights": {"pred": 1.0, "recon": 0.0, "cross": 0.0},
        "learnable_score_weights": False,
        "loss_weights": {"pred": 1.0, "recon": 0.0, "cross": 0.0},
        "tcn": {"levels": 2, "kernel_size": 3},
        "gru": {"layers": 1},
        "cross_sensor": {"hidden_dim": 16},
    }
    model = build_model(model_cfg, datamodule.feature_dim, datamodule.feature_groups, 24)
    loader = datamodule.loader("train", batch_size=8, shuffle=False)
    batch = next(iter(loader))
    outputs = model.training_step(batch)
    assert outputs["score_pred"].abs().sum().item() > 0
    assert outputs["score_recon"].abs().sum().item() == 0
    assert outputs["score_cross"].abs().sum().item() == 0
