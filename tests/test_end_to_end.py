from __future__ import annotations

from pathlib import Path

from cmad_lfa.datasets import DataModule
from cmad_lfa.evaluation import evaluate_model
from cmad_lfa.models import build_model
from cmad_lfa.training.engine import Trainer
from cmad_lfa.utils.random import seed_everything


def test_end_to_end_dummy_training_and_evaluation(tmp_path: Path) -> None:
    seed_everything(7)
    data_cfg = {
        "name": "synthetic",
        "root_dir": "data/raw/synthetic",
        "processed_dir": str(tmp_path / "processed"),
        "window_size": 20,
        "horizon": 1,
        "stride": 5,
        "train_ratio": 0.6,
        "val_ratio": 0.2,
        "calibration_ratio": 0.1,
        "test_ratio": 0.1,
        "normalization": "robust",
        "feature_group_strategy": "correlation",
        "feature_group_count": 2,
        "synthetic": {
            "num_series": 1,
            "series_length": 500,
            "num_features": 4,
            "anomaly_fraction": 0.06,
            "seed": 42,
        },
    }
    model_cfg = {
        "name": "cmad_lfa",
        "backbone": "gru",
        "hidden_dim": 24,
        "dropout": 0.1,
        "predictive_horizon": 1,
        "score_weights": {"pred": 1.0, "recon": 1.0, "cross": 0.5},
        "learnable_score_weights": False,
        "loss_weights": {"pred": 1.0, "recon": 1.0, "cross": 0.5},
        "tcn": {"levels": 2, "kernel_size": 3},
        "gru": {"layers": 1},
        "cross_sensor": {"hidden_dim": 16},
        "aggregator": {"normalization": "mad"},
        "calibration": {"method": "split", "alpha": 0.05},
    }
    train_cfg = {
        "epochs": 2,
        "batch_size": 16,
        "learning_rate": 1e-3,
        "weight_decay": 1e-5,
        "early_stopping_patience": 2,
        "gradient_clip_norm": 1.0,
        "mixed_precision": False,
        "save_every_epoch": False,
    }
    eval_cfg = {
        "threshold_grid_points": 25,
        "far_targets": [0.01, 0.05],
        "event_tolerance": 3,
        "postprocess_grid": {
            "k_values": [1, 2],
            "n_values": [1, 3],
            "cusum_thresholds": [1.5],
            "cusum_drifts": [0.1],
        },
    }
    runtime_cfg = {"seed": 7, "device": "cpu", "num_workers": 0}
    config = {
        "data": data_cfg,
        "model": model_cfg,
        "train": train_cfg,
        "eval": eval_cfg,
        "runtime": runtime_cfg,
        "experiment": {"output_dir": str(tmp_path / "run"), "name": "dummy"},
    }
    datamodule = DataModule(data_cfg, runtime_cfg).prepare()
    model = build_model(model_cfg, datamodule.feature_dim, datamodule.feature_groups, 20)
    trainer = Trainer(train_cfg, runtime_cfg, tmp_path / "run", config)
    trainer.fit(model, datamodule)
    evaluation = evaluate_model(
        model, datamodule, model_cfg, eval_cfg, runtime_cfg, str(tmp_path / "run")
    )
    assert "f1" in evaluation.metrics
    assert (tmp_path / "run" / "evaluation.json").exists()
