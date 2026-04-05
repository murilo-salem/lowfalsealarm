from __future__ import annotations

import pandas as pd

from cmad_lfa.datasets import DataModule
from cmad_lfa.datasets.industrial import _clean_frame


def test_synthetic_datamodule_prepares() -> None:
    data_cfg = {
        "name": "synthetic",
        "root_dir": "data/raw/synthetic",
        "processed_dir": "data/processed/synthetic",
        "window_size": 32,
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
            "series_length": 800,
            "num_features": 6,
            "anomaly_fraction": 0.05,
            "seed": 123,
        },
    }
    runtime_cfg = {"device": "cpu", "num_workers": 0}
    datamodule = DataModule(data_cfg, runtime_cfg).prepare()
    assert datamodule.feature_dim == 6
    assert len(datamodule.feature_groups) >= 1
    assert datamodule.windowed_bundle is not None
    assert datamodule.windowed_bundle.splits["train"].context.ndim == 3
    assert datamodule.windowed_bundle.splits["test"].labels.sum() > 0


def test_wadi_like_header_row_is_promoted() -> None:
    frame = pd.DataFrame(
        [
            ["Row", "Date", "Time", "SensorA", "Attack LABLE (1:No Attack, -1:Attack)"],
            ["1", "10/9/17", "00:00.0", "3.14", "1"],
            ["2", "10/9/17", "00:01.0", "2.72", "-1"],
        ],
        columns=["0", "1", "2", "3", "4"],
    )
    cleaned = _clean_frame(frame)
    assert cleaned.columns.tolist() == [
        "Row",
        "Date",
        "Time",
        "SensorA",
        "Attack LABLE (1:No Attack, -1:Attack)",
    ]
    assert cleaned.iloc[0]["SensorA"] == "3.14"
