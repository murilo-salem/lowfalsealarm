from __future__ import annotations

import numpy as np
import torch

from cmad_lfa.evaluation.event import contiguous_events, eventwise_metrics
from cmad_lfa.evaluation.low_far import recall_at_far_targets, threshold_sweep
from cmad_lfa.evaluation.point import pointwise_metrics
from cmad_lfa.evaluation.scoring import _apply_context_channel_dropout, _reduce_labels
from cmad_lfa.evaluation.separability import matched_far_metrics
from cmad_lfa.models.calibration.split import SplitConformalCalibrator
from cmad_lfa.models.smoothing.cusum import apply_cusum
from cmad_lfa.models.smoothing.kofn import apply_k_of_n


def test_split_conformal_and_smoothing() -> None:
    calibration_scores = np.array([0.1, 0.2, 0.3, 0.35, 0.4])
    test_scores = np.array([0.2, 0.5, 0.1, 0.6])
    calibrator = SplitConformalCalibrator(alpha=0.2).fit(calibration_scores)
    flags = calibrator.predict(test_scores)
    p_values = calibrator.p_values(test_scores)
    assert flags.tolist() == [0, 1, 0, 1]
    assert np.all((p_values >= 0.0) & (p_values <= 1.0))

    kofn = apply_k_of_n(np.array([0, 1, 0, 1, 1]), k=2, n=3)
    cusum = apply_cusum(np.array([0.1, 0.2, 0.9, 1.0, 0.1]), threshold=0.8, drift=0.1)
    assert kofn.shape == (5,)
    assert cusum.shape == (5,)


def test_split_conformal_p_values_match_naive_counting() -> None:
    calibration_scores = np.array([0.1, 0.2, 0.2, 0.35, 0.4, 0.8])
    test_scores = np.array([0.05, 0.2, 0.21, 0.8, 0.9])
    calibrator = SplitConformalCalibrator(alpha=0.1).fit(calibration_scores)
    expected = np.array(
        [
            ((calibration_scores >= score).sum() + 1) / (len(calibration_scores) + 1)
            for score in test_scores
        ]
    )
    actual = calibrator.p_values(test_scores)
    np.testing.assert_allclose(actual, expected)


def test_threshold_sweep_matches_naive_metrics() -> None:
    labels = np.array([0, 1, 0, 1, 1, 0])
    scores = np.array([0.1, 0.9, 0.3, 0.8, 0.4, 0.2])
    sweep = threshold_sweep(labels, scores, num_points=5)
    for row in sweep:
        predictions = (scores > row["threshold"]).astype(int)
        naive = pointwise_metrics(labels, scores, predictions)
        np.testing.assert_allclose(row["precision"], naive["precision"])
        np.testing.assert_allclose(row["recall"], naive["recall"])
        np.testing.assert_allclose(row["f1"], naive["f1"])
        np.testing.assert_allclose(row["far"], naive["far"])
        np.testing.assert_allclose(row["fpr"], naive["fpr"])

    recall = recall_at_far_targets(
        labels, scores, [0.0, 0.5], num_points=5, precomputed_sweep=sweep
    )
    assert set(recall) == {"recall_at_far_0", "recall_at_far_0.5"}


def test_point_and_event_metrics() -> None:
    labels = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    predictions = np.array([0, 0, 1, 0, 0, 1, 0, 0])
    scores = predictions.astype(float)
    point = pointwise_metrics(labels, scores, predictions)
    event = eventwise_metrics(labels, predictions, tolerance=1)
    events = contiguous_events(labels)
    assert len(events) == 2
    assert point["precision"] > 0
    assert event["event_recall"] > 0


def test_label_reduction_and_context_dropout() -> None:
    labels = torch.tensor([[0, 1, 0], [0, 0, 0], [1, 1, 1]])
    assert _reduce_labels(labels, "first").tolist() == [0.0, 0.0, 1.0]
    assert _reduce_labels(labels, "last").tolist() == [0.0, 0.0, 1.0]
    assert _reduce_labels(labels, "any").tolist() == [1.0, 0.0, 1.0]

    batch = {
        "context": torch.ones(4, 6, 5),
        "future": torch.zeros(4, 1, 5),
        "labels": torch.zeros(4, 1),
    }
    dropped = _apply_context_channel_dropout(batch, dropout_rate=0.9, generator=torch.Generator())
    assert dropped["context"].shape == batch["context"].shape
    assert torch.all(dropped["context"].sum(dim=1).sum(dim=1) > 0)


def test_matched_far_metrics_respects_budget() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 0])
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.75, 0.25, 0.15, 0.7, 0.05])
    metrics = matched_far_metrics(
        labels,
        scores,
        far_target=0.2,
        threshold_grid_points=20,
        tolerance=1,
    )
    assert metrics["empirical_far"] <= 0.2
    assert metrics["recall"] > 0.0
