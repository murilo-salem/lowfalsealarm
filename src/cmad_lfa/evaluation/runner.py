from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from cmad_lfa.evaluation.calibration import (
    coverage_gap,
    expected_calibration_error,
    reliability_diagram,
)
from cmad_lfa.evaluation.event import eventwise_metrics
from cmad_lfa.evaluation.low_far import recall_at_far_targets, restricted_pr_auc, threshold_sweep
from cmad_lfa.evaluation.point import pointwise_metrics
from cmad_lfa.evaluation.scoring import (
    RobustScoreNormalizer,
    collect_split_scores,
    recompute_total_score,
    resolve_score_weights,
)
from cmad_lfa.models.calibration import (
    MondrianConformalCalibrator,
    RollingConformalCalibrator,
    SplitConformalCalibrator,
)
from cmad_lfa.models.smoothing import apply_cusum, apply_k_of_n
from cmad_lfa.utils.io import save_json


@dataclass(slots=True)
class EvaluationArtifacts:
    metrics: dict[str, float]
    smoothing: dict[str, Any]
    threshold: float | None
    p_values: list[float]


def evaluate_model(
    model: Any,
    datamodule: Any,
    model_cfg: dict[str, Any],
    eval_cfg: dict[str, Any],
    runtime_cfg: dict[str, Any],
    output_dir: str,
) -> EvaluationArtifacts:
    batch_size = 256
    calibration = collect_split_scores(
        model,
        datamodule,
        "calibration",
        batch_size,
        runtime_cfg["device"],
        label_reduction=str(eval_cfg.get("label_reduction", "first")),
    )
    val = collect_split_scores(
        model,
        datamodule,
        "val",
        batch_size,
        runtime_cfg["device"],
        label_reduction=str(eval_cfg.get("label_reduction", "first")),
    )
    test = collect_split_scores(
        model,
        datamodule,
        "test",
        batch_size,
        runtime_cfg["device"],
        label_reduction=str(eval_cfg.get("label_reduction", "first")),
        channel_dropout_rate=float(eval_cfg.get("test_channel_dropout_rate", 0.0)),
        dropout_seed=int(eval_cfg.get("test_channel_dropout_seed", runtime_cfg.get("seed", 0))),
    )

    weights = resolve_score_weights(model_cfg)
    if str(model_cfg.get("aggregator", {}).get("normalization", "none")).lower() == "mad":
        normalizer = RobustScoreNormalizer.fit(calibration)
        calibration = normalizer.transform(calibration)
        val = normalizer.transform(val)
        test = normalizer.transform(test)

    calibration.score_total = recompute_total_score(calibration, weights)
    val.score_total = recompute_total_score(val, weights)
    test.score_total = recompute_total_score(test, weights)

    calibration_method = str(model_cfg.get("calibration", {}).get("method", "split")).lower()
    alpha = float(model_cfg.get("calibration", {}).get("alpha", 0.01))
    val_flags, threshold, _ = _apply_calibration(
        calibration_method, alpha, model_cfg, calibration, val
    )
    test_flags, _, test_p_values = _apply_calibration(
        calibration_method, alpha, model_cfg, calibration, test
    )

    smoothing = _select_smoothing(val.score_total, val.labels, val_flags, eval_cfg)
    test_predictions = _apply_smoothing(test.score_total, test_flags, smoothing)
    sweep = threshold_sweep(test.labels, test.score_total, int(eval_cfg["threshold_grid_points"]))
    reliability = reliability_diagram(test.labels, 1.0 - np.asarray(test_p_values))
    metrics = _compute_metrics(
        test.labels,
        test.score_total,
        test_predictions,
        test_p_values,
        alpha,
        eval_cfg,
        precomputed_sweep=sweep,
    )
    save_json(
        f"{output_dir}/evaluation.json",
        {
            "metrics": metrics,
            "smoothing": smoothing,
            "threshold": threshold,
            "p_values": test_p_values.tolist(),
            "sweep": sweep,
            "reliability": reliability,
        },
    )
    save_json(
        f"{output_dir}/score_components.json",
        {
            "test": {
                "labels": test.labels.tolist(),
                "score_total": test.score_total.tolist(),
                "score_pred": test.score_pred.tolist(),
                "score_recon": test.score_recon.tolist(),
                "score_cross": test.score_cross.tolist(),
                "predictions": test_predictions.tolist(),
            }
        },
    )
    return EvaluationArtifacts(
        metrics=metrics, smoothing=smoothing, threshold=threshold, p_values=test_p_values.tolist()
    )


def _apply_calibration(
    method: str,
    alpha: float,
    model_cfg: dict[str, Any],
    calibration_split: Any,
    target_split: Any,
) -> tuple[np.ndarray, float | None, np.ndarray]:
    if method == "split":
        split_calibrator = SplitConformalCalibrator(alpha).fit(calibration_split.score_total)
        return (
            split_calibrator.predict(target_split.score_total),
            split_calibrator.threshold(),
            split_calibrator.p_values(target_split.score_total),
        )
    if method == "fixed":
        threshold = float(np.quantile(calibration_split.score_total, 1.0 - alpha, method="linear"))
        flags = (np.asarray(target_split.score_total) > threshold).astype(np.int64)
        p_values = np.where(flags == 1, 0.0, 1.0)
        return flags, threshold, p_values
    if method == "rolling":
        rolling_calibrator = RollingConformalCalibrator(
            alpha,
            int(model_cfg.get("calibration", {}).get("rolling_window", 512)),
        ).fit(calibration_split.score_total)
        flags, thresholds, p_values = rolling_calibrator.calibrate_sequence(
            target_split.score_total
        )
        return flags, float(np.median(thresholds)), p_values
    if method == "mondrian":
        mondrian_calibrator = MondrianConformalCalibrator(
            alpha,
            int(model_cfg.get("calibration", {}).get("mondrian_clusters", 4)),
        ).fit(calibration_split.features, calibration_split.score_total)
        flags, thresholds = mondrian_calibrator.predict(
            target_split.features,
            target_split.score_total,
        )
        median_threshold = float(np.median(thresholds))
        p_values = np.where(flags == 1, 0.0, 1.0)
        return flags, median_threshold, p_values
    raise ValueError(f"Unsupported calibration method: {method}")


def _compute_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    predictions: np.ndarray,
    p_values: np.ndarray,
    alpha: float,
    eval_cfg: dict[str, Any],
    precomputed_sweep: list[dict[str, float]] | None = None,
) -> dict[str, float]:
    metrics = pointwise_metrics(labels, scores, predictions)
    metrics.update(eventwise_metrics(labels, predictions, int(eval_cfg["event_tolerance"])))
    sweep = precomputed_sweep or threshold_sweep(
        labels, scores, int(eval_cfg["threshold_grid_points"])
    )
    metrics.update(
        recall_at_far_targets(
            labels,
            scores,
            [float(target) for target in eval_cfg["far_targets"]],
            int(eval_cfg["threshold_grid_points"]),
            precomputed_sweep=sweep,
        )
    )
    max_far = max(float(target) for target in eval_cfg["far_targets"])
    metrics["restricted_pr_auc"] = restricted_pr_auc(sweep, max_far)
    anomaly_probs = 1.0 - np.asarray(p_values)
    metrics["ece"] = expected_calibration_error(labels, anomaly_probs)
    metrics["coverage_gap"] = coverage_gap(labels, predictions, alpha)
    return metrics


def _select_smoothing(
    scores: np.ndarray,
    labels: np.ndarray,
    base_flags: np.ndarray,
    eval_cfg: dict[str, Any],
) -> dict[str, Any]:
    candidates = [{"method": "none"}]
    grid = eval_cfg.get("postprocess_grid", {})
    for k in grid.get("k_values", []):
        for n in grid.get("n_values", []):
            if int(k) <= int(n):
                candidates.append({"method": "kofn", "k": int(k), "n": int(n)})
    for threshold in grid.get("cusum_thresholds", []):
        for drift in grid.get("cusum_drifts", []):
            candidates.append(
                {
                    "method": "cusum",
                    "threshold": float(threshold),
                    "drift": float(drift),
                }
            )

    best_candidate = candidates[0]
    best_value = float("-inf")
    for candidate in candidates:
        predictions = _apply_smoothing(scores, base_flags, candidate)
        metrics = pointwise_metrics(labels, scores, predictions)
        event = eventwise_metrics(labels, predictions, int(eval_cfg["event_tolerance"]))
        objective = event["event_f1"] + metrics["recall"] - metrics["far"]
        if objective > best_value:
            best_value = objective
            best_candidate = candidate
    return best_candidate


def _apply_smoothing(
    scores: np.ndarray, base_flags: np.ndarray, candidate: dict[str, Any]
) -> np.ndarray:
    method = candidate["method"]
    if method == "none":
        return np.asarray(base_flags).astype(np.int64)
    if method == "kofn":
        return apply_k_of_n(base_flags, int(candidate["k"]), int(candidate["n"]))
    if method == "cusum":
        shifted = np.maximum(0.0, np.asarray(scores) - np.median(scores))
        return apply_cusum(shifted, float(candidate["threshold"]), float(candidate["drift"]))
    raise ValueError(f"Unsupported smoothing method: {method}")


def calibration_report(labels: np.ndarray, p_values: np.ndarray) -> list[dict[str, float]]:
    return reliability_diagram(labels, 1.0 - np.asarray(p_values))
