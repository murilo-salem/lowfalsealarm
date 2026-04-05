from __future__ import annotations

import numpy as np

from cmad_lfa.evaluation.separability import (
    component_separability_metrics,
    event_detection_breakdown,
    ks_distance,
    overlap_coefficient,
)
from cmad_lfa.preprocessing.grouping import infer_feature_groups


def test_manual_subsystem_grouping_preserves_alphanumeric_stage_tokens() -> None:
    feature_names = [
        "2A_AIT_001_PV",
        "2A_AIT_002_PV",
        "2B_AIT_001_PV",
        "2B_AIT_002_PV",
        "3_FIT_001_PV",
        "LEAK_DIFF_PRESSURE",
    ]
    X = np.random.default_rng(0).normal(size=(128, len(feature_names))).astype(np.float32)

    manual_groups = infer_feature_groups(X, feature_names, "manual", group_count=4)
    subsystem_groups = infer_feature_groups(X, feature_names, "manual_subsystem", group_count=4)

    assert any(sorted(group) == [0, 1, 2, 3] for group in manual_groups)
    assert any(sorted(group) == [0, 1] for group in subsystem_groups)
    assert any(sorted(group) == [2, 3] for group in subsystem_groups)


def test_separability_metrics_and_event_breakdown_are_informative() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0], dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.85, 0.15, 0.2, 0.7, 0.75, 0.1, 0.2])

    metrics = component_separability_metrics(
        labels,
        scores,
        far_targets=[0.01, 0.05],
        threshold_grid_points=32,
    )
    assert metrics["roc_auc"] > 0.9
    assert metrics["ks_distance"] > 0.5
    assert metrics["overlap_coefficient"] < 0.5

    breakdown = event_detection_breakdown(
        labels,
        scores,
        far_target=0.05,
        threshold_grid_points=32,
        tolerance=1,
    )
    assert breakdown["event_metrics"]["event_recall"] > 0.5
    assert len(breakdown["detected_events"]) >= 1

    normal_scores = scores[labels == 0]
    anomaly_scores = scores[labels == 1]
    assert ks_distance(normal_scores, anomaly_scores) == metrics["ks_distance"]
    assert 0.0 <= overlap_coefficient(normal_scores, anomaly_scores) <= 1.0
