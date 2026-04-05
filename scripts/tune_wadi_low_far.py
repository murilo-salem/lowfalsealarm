from __future__ import annotations

import csv
import json
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cmad_lfa.datasets import DataModule
from cmad_lfa.evaluation.event import eventwise_metrics
from cmad_lfa.evaluation.low_far import recall_at_far_targets, restricted_pr_auc, threshold_sweep
from cmad_lfa.evaluation.scoring import RobustScoreNormalizer, collect_split_scores
from cmad_lfa.models import build_model
from cmad_lfa.models.calibration import SplitConformalCalibrator
from cmad_lfa.models.smoothing import apply_cusum, apply_k_of_n
from cmad_lfa.training.engine import load_trained_model
from cmad_lfa.utils.io import ensure_dir, save_json

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs" / "wadi_full"
CACHE_PATH = RUN_DIR / "low_far_tuning_scores.npz"
CSV_PATH = ROOT / "reports" / "tables" / "wadi_low_far_tuning.csv"
JSON_PATH = ROOT / "reports" / "tables" / "wadi_low_far_tuning_summary.json"

WEIGHT_OPTIONS: dict[str, dict[str, float]] = {
    "all_equal": {"pred": 1.0, "recon": 1.0, "cross": 1.0},
    "pred_recon": {"pred": 1.0, "recon": 1.0, "cross": 0.0},
    "pred_only": {"pred": 1.0, "recon": 0.0, "cross": 0.0},
    "recon_only": {"pred": 0.0, "recon": 1.0, "cross": 0.0},
    "cross_only": {"pred": 0.0, "recon": 0.0, "cross": 1.0},
    "all_cross_0p25": {"pred": 1.0, "recon": 1.0, "cross": 0.25},
    "all_cross_0p10": {"pred": 1.0, "recon": 1.0, "cross": 0.10},
    "pred_cross_0p25": {"pred": 1.0, "recon": 0.0, "cross": 0.25},
    "recon_cross_0p25": {"pred": 0.0, "recon": 1.0, "cross": 0.25},
    "pred_1_recon_0p5": {"pred": 1.0, "recon": 0.5, "cross": 0.0},
    "pred_1_recon_0p25": {"pred": 1.0, "recon": 0.25, "cross": 0.0},
    "pred_0p5_recon_1": {"pred": 0.5, "recon": 1.0, "cross": 0.0},
}
NORMALIZATION_OPTIONS = ["mad", "none"]
ALPHAS = [0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02]
FAR_BUDGETS = [0.01, 0.05]
TARGET_LABEL = "tuned_low_far"


def main() -> None:
    config = json.loads((RUN_DIR / "config.json").read_text(encoding="utf-8"))
    baseline = json.loads((RUN_DIR / "summary.json").read_text(encoding="utf-8"))
    scores = load_or_collect_scores(config)
    smoothing_candidates = make_smoothing_candidates()
    rows = evaluate_grid(scores, config, smoothing_candidates)
    rows.sort(key=lambda row: row["selection_rank"], reverse=True)
    write_csv(rows)
    summary = build_summary(rows, baseline)
    save_json(JSON_PATH, summary)
    print_summary(summary)


def load_or_collect_scores(config: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    if CACHE_PATH.exists():
        with np.load(CACHE_PATH) as payload:
            return {
                split: {
                    "labels": payload[f"{split}_labels"],
                    "score_pred": payload[f"{split}_score_pred"],
                    "score_recon": payload[f"{split}_score_recon"],
                    "score_cross": payload[f"{split}_score_cross"],
                }
                for split in ("calibration", "val", "test")
            }

    datamodule = DataModule(config["data"], config["runtime"]).prepare()
    model = build_model(
        config["model"],
        feature_dim=datamodule.feature_dim,
        feature_groups=datamodule.feature_groups,
        window_size=int(config["data"]["window_size"]),
    )
    model = load_trained_model(model, RUN_DIR / "best_model.pt")
    if isinstance(model, torch.nn.Module):
        model.eval()

    collected = {}
    for split in ("calibration", "val", "test"):
        scored = collect_split_scores(
            model,
            datamodule,
            split,
            batch_size=256,
            device_name=str(config["runtime"]["device"]),
        )
        collected[split] = {
            "labels": scored.labels.astype(np.int64),
            "score_pred": scored.score_pred.astype(float),
            "score_recon": scored.score_recon.astype(float),
            "score_cross": scored.score_cross.astype(float),
        }

    np.savez_compressed(
        CACHE_PATH,
        **{
            f"{split}_{name}": values
            for split, split_values in collected.items()
            for name, values in split_values.items()
        },
    )
    return collected


def make_smoothing_candidates() -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = [{"method": "none"}]
    for k, n in [(3, 5), (5, 5), (5, 7), (7, 7), (7, 9), (9, 11), (11, 13)]:
        candidates.append({"method": "kofn", "k": k, "n": n})
    for threshold, drift in product([5.0, 10.0, 15.0, 20.0], [0.05, 0.1, 0.2]):
        candidates.append({"method": "cusum", "threshold": threshold, "drift": drift})
    return candidates


def evaluate_grid(
    scores: dict[str, dict[str, np.ndarray]],
    config: dict[str, Any],
    smoothing_candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    far_targets = [float(target) for target in config["eval"]["far_targets"]]
    max_far = max(far_targets)
    tolerance = int(config["eval"]["event_tolerance"])
    threshold_grid_points = int(config["eval"]["threshold_grid_points"])
    rows: list[dict[str, Any]] = []

    for normalization in NORMALIZATION_OPTIONS:
        normalized = transform_scores(scores, normalization)
        for weight_name, weights in WEIGHT_OPTIONS.items():
            calibration_total = combine_scores(normalized["calibration"], weights)
            val_total = combine_scores(normalized["val"], weights)
            test_total = combine_scores(normalized["test"], weights)

            val_score_metrics = score_metrics(
                normalized["val"]["labels"], val_total, far_targets, max_far, threshold_grid_points
            )
            test_score_metrics = score_metrics(
                normalized["test"]["labels"],
                test_total,
                far_targets,
                max_far,
                threshold_grid_points,
            )

            for alpha in ALPHAS:
                calibrator = SplitConformalCalibrator(alpha).fit(calibration_total)
                val_flags = calibrator.predict(val_total)
                test_flags = calibrator.predict(test_total)
                best_smoothing, val_operating = select_smoothing(
                    val_total,
                    normalized["val"]["labels"],
                    val_flags,
                    smoothing_candidates,
                    tolerance,
                )
                test_predictions = apply_smoothing(best_smoothing, test_total, test_flags)
                test_operating = operating_metrics(
                    normalized["test"]["labels"], test_predictions, tolerance
                )
                row = {
                    "label": TARGET_LABEL,
                    "normalization": normalization,
                    "weight_name": weight_name,
                    "weights": json.dumps(weights, sort_keys=True),
                    "alpha": alpha,
                    "smoothing": json.dumps(best_smoothing, sort_keys=True),
                    **prefix_metrics("val_score", val_score_metrics),
                    **prefix_metrics("test_score", test_score_metrics),
                    **prefix_metrics("val_operating", val_operating),
                    **prefix_metrics("test_operating", test_operating),
                }
                row["selection_rank"] = selection_rank(row)
                rows.append(row)
    return rows


def transform_scores(
    scores: dict[str, dict[str, np.ndarray]],
    normalization: str,
) -> dict[str, dict[str, np.ndarray]]:
    transformed = {
        split: {name: values.copy() for name, values in split_values.items()}
        for split, split_values in scores.items()
    }
    if normalization != "mad":
        return transformed

    calibration_medians: dict[str, float] = {}
    calibration_mads: dict[str, float] = {}
    for key in ("score_pred", "score_recon", "score_cross"):
        values = transformed["calibration"][key]
        med = float(np.median(values))
        mad = float(np.median(np.abs(values - med)))
        calibration_medians[key] = med
        calibration_mads[key] = mad if mad > 0.0 else 1.0

    normalizer = RobustScoreNormalizer(
        medians=calibration_medians,
        mads=calibration_mads,
    )
    for split in ("calibration", "val", "test"):
        split_values = transformed[split]
        split_values["score_pred"] = (
            split_values["score_pred"] - normalizer.medians["score_pred"]
        ) / normalizer.mads["score_pred"]
        split_values["score_recon"] = (
            split_values["score_recon"] - normalizer.medians["score_recon"]
        ) / normalizer.mads["score_recon"]
        split_values["score_cross"] = (
            split_values["score_cross"] - normalizer.medians["score_cross"]
        ) / normalizer.mads["score_cross"]
    return transformed


def combine_scores(split: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    weight_sum = sum(weights.values()) or 1.0
    total = (
        weights["pred"] * split["score_pred"]
        + weights["recon"] * split["score_recon"]
        + weights["cross"] * split["score_cross"]
    )
    return total / weight_sum


def score_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    far_targets: list[float],
    max_far: float,
    threshold_grid_points: int,
) -> dict[str, float]:
    sweep = threshold_sweep(labels, scores, threshold_grid_points)
    metrics = recall_at_far_targets(
        labels,
        scores,
        far_targets,
        threshold_grid_points,
        precomputed_sweep=sweep,
    )
    metrics["restricted_pr_auc"] = restricted_pr_auc(sweep, max_far)
    return metrics


def select_smoothing(
    scores: np.ndarray,
    labels: np.ndarray,
    base_flags: np.ndarray,
    candidates: list[dict[str, Any]],
    tolerance: int,
) -> tuple[dict[str, Any], dict[str, float]]:
    best_candidate = candidates[0]
    best_metrics = operating_metrics(labels, base_flags, tolerance)
    best_rank = smoothing_rank(best_metrics)
    for candidate in candidates[1:]:
        predictions = apply_smoothing(candidate, scores, base_flags)
        metrics = operating_metrics(labels, predictions, tolerance)
        rank = smoothing_rank(metrics)
        if rank > best_rank:
            best_candidate = candidate
            best_metrics = metrics
            best_rank = rank
    return best_candidate, best_metrics


def apply_smoothing(
    candidate: dict[str, Any], scores: np.ndarray, base_flags: np.ndarray
) -> np.ndarray:
    method = candidate["method"]
    if method == "none":
        return np.asarray(base_flags, dtype=np.int64)
    if method == "kofn":
        return apply_k_of_n(base_flags, int(candidate["k"]), int(candidate["n"]))
    if method == "cusum":
        shifted = np.maximum(0.0, np.asarray(scores) - np.median(scores))
        return apply_cusum(shifted, float(candidate["threshold"]), float(candidate["drift"]))
    raise ValueError(f"Unsupported smoothing method: {method}")


def operating_metrics(
    labels: np.ndarray, predictions: np.ndarray, tolerance: int
) -> dict[str, float]:
    y_true = np.asarray(labels, dtype=np.int64)
    y_pred = np.asarray(predictions, dtype=np.int64)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(
        (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    )
    normal_count = max(1, int((y_true == 0).sum()))
    event = eventwise_metrics(y_true, y_pred, tolerance)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "far": float(fp / normal_count),
        "event_precision": event["event_precision"],
        "event_recall": event["event_recall"],
        "event_f1": event["event_f1"],
        "mean_time_to_detection": event["mean_time_to_detection"],
    }


def smoothing_rank(metrics: dict[str, float]) -> tuple[float, ...]:
    budget = FAR_BUDGETS[-1]
    feasible = metrics["far"] <= budget
    if feasible:
        return (
            1.0,
            metrics["event_f1"],
            metrics["event_recall"],
            metrics["recall"],
            -metrics["far"],
            metrics["f1"],
        )
    return (
        0.0,
        -metrics["far"],
        metrics["event_f1"],
        metrics["event_recall"],
        metrics["recall"],
        metrics["f1"],
    )


def selection_rank(row: dict[str, Any]) -> float:
    budget = FAR_BUDGETS[-1]
    feasible = row["val_operating_far"] <= budget
    if feasible:
        return (
            1_000_000.0
            + 10_000.0 * row["val_score_recall_at_far_0.05"]
            + 1_000.0 * row["val_operating_event_f1"]
            + 100.0 * row["val_operating_event_recall"]
            + 10.0 * row["val_operating_recall"]
            - row["val_operating_far"]
        )
    return (
        1_000.0 * (1.0 - row["val_operating_far"])
        + 100.0 * row["val_score_recall_at_far_0.05"]
        + 10.0 * row["val_operating_event_f1"]
        + row["val_operating_recall"]
    )


def build_summary(rows: list[dict[str, Any]], baseline: dict[str, Any]) -> dict[str, Any]:
    zero_far_rows = [row for row in rows if row["test_operating_far"] == 0.0]
    under_001_rows = [row for row in rows if row["test_operating_far"] <= 0.01]
    under_005_rows = [row for row in rows if row["test_operating_far"] <= 0.05]
    return {
        "baseline": baseline,
        "selection_note": (
            "WADI validation is normal-only in this pipeline. The sweep can tune false alarms on "
            "validation, but recall and event-wise detection comparisons below are analysis on the "
            "held-out test set and should not be read as validation-selected model selection."
        ),
        "val_has_positives": False,
        "best_zero_far_candidate": compact_row(
            max(
                zero_far_rows,
                key=lambda row: (
                    row["test_operating_event_f1"],
                    row["test_operating_recall"],
                    row["test_score_recall_at_far_0.05"],
                ),
            )
        ),
        "best_test_event_f1_under_far_0.01": compact_row(
            max(
                under_001_rows,
                key=lambda row: (
                    row["test_operating_event_f1"],
                    row["test_operating_recall"],
                    row["test_score_recall_at_far_0.01"],
                ),
            )
        ),
        "best_test_event_f1_under_far_0.05": compact_row(
            max(
                under_005_rows,
                key=lambda row: (
                    row["test_operating_event_f1"],
                    row["test_operating_recall"],
                    row["test_score_recall_at_far_0.05"],
                ),
            )
        ),
        "best_test_recall_under_far_0.05": compact_row(
            max(
                under_005_rows,
                key=lambda row: (
                    row["test_operating_recall"],
                    row["test_operating_event_f1"],
                    row["test_score_recall_at_far_0.05"],
                ),
            )
        ),
        "best_test_score_recall_at_far_0.05": compact_row(
            max(
                rows,
                key=lambda row: (
                    row["test_score_recall_at_far_0.05"],
                    row["test_score_restricted_pr_auc"],
                    -row["test_operating_far"],
                ),
            )
        ),
        "best_test_restricted_pr_auc": compact_row(
            max(
                rows,
                key=lambda row: (
                    row["test_score_restricted_pr_auc"],
                    row["test_score_recall_at_far_0.05"],
                    -row["test_operating_far"],
                ),
            )
        ),
        "rows_evaluated": len(rows),
        "search_space": {
            "normalizations": NORMALIZATION_OPTIONS,
            "weight_options": WEIGHT_OPTIONS,
            "alphas": ALPHAS,
        },
    }


def prefix_metrics(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": float(value) for key, value in metrics.items()}


def compact_row(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "label",
        "normalization",
        "weight_name",
        "weights",
        "alpha",
        "smoothing",
        "val_score_recall_at_far_0.01",
        "val_score_recall_at_far_0.05",
        "val_score_restricted_pr_auc",
        "val_operating_far",
        "val_operating_recall",
        "val_operating_f1",
        "val_operating_event_f1",
        "test_score_recall_at_far_0.01",
        "test_score_recall_at_far_0.05",
        "test_score_restricted_pr_auc",
        "test_operating_far",
        "test_operating_recall",
        "test_operating_f1",
        "test_operating_event_f1",
    ]
    return {key: row[key] for key in keys}


def write_csv(rows: list[dict[str, Any]]) -> None:
    ensure_dir(CSV_PATH.parent)
    fieldnames = list(rows[0].keys())
    with CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary: dict[str, Any]) -> None:
    baseline = summary["baseline"]["metrics"]
    zero_far = summary["best_zero_far_candidate"]
    best_event_001 = summary["best_test_event_f1_under_far_0.01"]
    best_event_005 = summary["best_test_event_f1_under_far_0.05"]
    best_recall_005 = summary["best_test_recall_under_far_0.05"]
    best_score = summary["best_test_score_recall_at_far_0.05"]
    print("Baseline WADI")
    print(
        f"  far={baseline['far']:.4f} recall={baseline['recall']:.4f} "
        f"event_f1={baseline['event_f1']:.4f} "
        f"recall@FAR0.05={baseline['recall_at_far_0.05']:.4f}"
    )
    print("Validation note")
    print(f"  {summary['selection_note']}")
    print("Best zero-FAR test candidate (analysis-only)")
    print(
        f"  weights={zero_far['weight_name']} alpha={zero_far['alpha']} "
        f"norm={zero_far['normalization']} smoothing={zero_far['smoothing']}"
    )
    print(
        f"  test far={zero_far['test_operating_far']:.4f} "
        f"test recall={zero_far['test_operating_recall']:.4f} "
        f"test event_f1={zero_far['test_operating_event_f1']:.4f} "
        f"test recall@FAR0.05={zero_far['test_score_recall_at_far_0.05']:.4f}"
    )
    print("Best event-F1 with test FAR <= 0.01 (analysis-only)")
    print(
        f"  weights={best_event_001['weight_name']} alpha={best_event_001['alpha']} "
        f"norm={best_event_001['normalization']} smoothing={best_event_001['smoothing']}"
    )
    print(
        f"  test far={best_event_001['test_operating_far']:.4f} "
        f"test recall={best_event_001['test_operating_recall']:.4f} "
        f"test event_f1={best_event_001['test_operating_event_f1']:.4f} "
        f"test recall@FAR0.05={best_event_001['test_score_recall_at_far_0.05']:.4f}"
    )
    print("Best event-F1 with test FAR <= 0.05 (analysis-only)")
    print(
        f"  weights={best_event_005['weight_name']} alpha={best_event_005['alpha']} "
        f"norm={best_event_005['normalization']} smoothing={best_event_005['smoothing']}"
    )
    print(
        f"  test far={best_event_005['test_operating_far']:.4f} "
        f"test recall={best_event_005['test_operating_recall']:.4f} "
        f"test event_f1={best_event_005['test_operating_event_f1']:.4f} "
        f"test recall@FAR0.05={best_event_005['test_score_recall_at_far_0.05']:.4f}"
    )
    print("Best recall with test FAR <= 0.05 (analysis-only)")
    print(
        f"  weights={best_recall_005['weight_name']} alpha={best_recall_005['alpha']} "
        f"norm={best_recall_005['normalization']} smoothing={best_recall_005['smoothing']}"
    )
    print(
        f"  test far={best_recall_005['test_operating_far']:.4f} "
        f"test recall={best_recall_005['test_operating_recall']:.4f} "
        f"test event_f1={best_recall_005['test_operating_event_f1']:.4f} "
        f"test recall@FAR0.05={best_recall_005['test_score_recall_at_far_0.05']:.4f}"
    )
    print("Best score ranking at FAR <= 0.05 (analysis-only)")
    print(
        f"  weights={best_score['weight_name']} alpha={best_score['alpha']} "
        f"norm={best_score['normalization']} smoothing={best_score['smoothing']}"
    )
    print(
        f"  operating_far={best_score['test_operating_far']:.4f} "
        f"recall@FAR0.05={best_score['test_score_recall_at_far_0.05']:.4f} "
        f"restricted_pr_auc={best_score['test_score_restricted_pr_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
