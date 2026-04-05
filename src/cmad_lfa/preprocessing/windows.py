from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from cmad_lfa.datasets.types import TimeSeriesSplit, WindowedBundle, WindowedSplit


def make_windows(
    split: TimeSeriesSplit,
    window_size: int,
    horizon: int,
    stride: int,
) -> WindowedSplit:
    total = len(split.X)
    last_start = total - window_size - horizon + 1
    if last_start <= 0:
        feature_dim = split.X.shape[1]
        context = np.empty((0, window_size, feature_dim), dtype=np.float32)
        future = np.empty((0, horizon, feature_dim), dtype=np.float32)
        labels = np.empty((0, horizon), dtype=np.int64)
        future_timestamps = None
    else:
        context = sliding_window_view(split.X, window_shape=window_size, axis=0).transpose(0, 2, 1)
        future = sliding_window_view(
            split.X[window_size:],
            window_shape=horizon,
            axis=0,
        ).transpose(0, 2, 1)
        labels = sliding_window_view(
            split.y[window_size:],
            window_shape=horizon,
            axis=0,
        )
        context = context[:last_start:stride]
        future = future[::stride]
        labels = labels[::stride]
        if split.timestamps is None:
            future_timestamps = None
        else:
            future_timestamps = sliding_window_view(
                split.timestamps[window_size:],
                window_shape=horizon,
                axis=0,
            )[::stride]
    return WindowedSplit(
        name=split.name,
        context=context,
        future=future,
        labels=labels,
        future_timestamps=future_timestamps,
    )


def window_bundle(
    dataset_name: str,
    splits: dict[str, TimeSeriesSplit],
    feature_names: list[str],
    feature_groups: list[list[int]],
    window_size: int,
    horizon: int,
    stride: int,
    metadata: dict[str, object] | None = None,
) -> WindowedBundle:
    return WindowedBundle(
        dataset_name=dataset_name,
        splits={
            split_name: make_windows(split, window_size, horizon, stride)
            for split_name, split in splits.items()
        },
        feature_names=feature_names,
        feature_groups=feature_groups,
        metadata=metadata or {},
    )
