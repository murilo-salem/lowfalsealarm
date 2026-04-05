from __future__ import annotations

from typing import Any

import numpy as np

from cmad_lfa.datasets.base import BaseDatasetAdapter
from cmad_lfa.datasets.types import TimeSeriesSplit


class SyntheticDatasetAdapter(BaseDatasetAdapter):
    def load_raw(self) -> dict[str, Any]:
        spec = self.cfg["synthetic"]
        return {"spec": spec}

    def clean(self, raw: dict[str, Any]) -> dict[str, Any]:
        return raw

    def split(
        self, cleaned: dict[str, Any]
    ) -> tuple[dict[str, TimeSeriesSplit], list[str], dict[str, Any]]:
        spec = cleaned["spec"]
        rng = np.random.default_rng(int(spec["seed"]))
        length = int(spec["series_length"])
        num_features = int(spec["num_features"])
        time = np.arange(length, dtype=np.float32)
        base = []
        for feature_index in range(num_features):
            phase = rng.uniform(0.0, 2.0 * np.pi)
            frequency = rng.uniform(0.005, 0.03)
            trend = rng.uniform(-0.001, 0.001) * time
            signal = np.sin(time * frequency + phase) + 0.5 * np.cos(time * frequency * 0.5)
            noise = rng.normal(loc=0.0, scale=0.05, size=length)
            coupled = 0.0 if feature_index == 0 else 0.15 * base[0]
            base.append(signal + trend + noise + coupled)
        X = np.stack(base, axis=1).astype(np.float32)
        y = np.zeros(length, dtype=np.int64)

        anomaly_count = max(5, int(length * float(spec["anomaly_fraction"])))
        starts = rng.choice(np.arange(length // 2, length - 20), size=anomaly_count, replace=False)
        for start in starts.tolist():
            width = int(rng.integers(5, 20))
            end = min(length, start + width)
            affected = rng.choice(num_features, size=max(1, num_features // 4), replace=False)
            X[start:end, affected] += rng.normal(
                3.0, 0.8, size=(end - start, len(affected))
            ).astype(np.float32)
            y[start:end] = 1

        train, val, calibration = self._split_train_only_series(
            X[: int(length * 0.8)], time[: int(length * 0.8)]
        )
        test_start = int(length * 0.8)
        test = TimeSeriesSplit(
            name="test",
            X=X[test_start:],
            y=y[test_start:],
            timestamps=time[test_start:],
        )
        feature_names = [f"sensor_{index:02d}" for index in range(num_features)]
        metadata = {"source": "synthetic", "anomaly_fraction": float(y.mean())}
        return (
            {
                "train": train,
                "val": val,
                "calibration": calibration,
                "test": test,
            },
            feature_names,
            metadata,
        )
