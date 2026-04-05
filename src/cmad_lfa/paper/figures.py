from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cmad_lfa.utils.io import ensure_dir, load_json


def generate_run_figures(run_dir: str | Path, output_dir: str | Path) -> dict[str, Path]:
    run_path = Path(run_dir)
    output_path = ensure_dir(output_dir)
    evaluation = load_json(run_path / "evaluation.json")
    components = load_json(run_path / "score_components.json")["test"]

    recall_far_path = output_path / f"{run_path.name}_recall_far.png"
    pr_curve_path = output_path / f"{run_path.name}_pr_curve.png"
    reliability_path = output_path / f"{run_path.name}_reliability.png"
    timeline_path = output_path / f"{run_path.name}_score_timeline.png"

    _plot_recall_far(evaluation["sweep"], recall_far_path)
    _plot_pr_curve(evaluation["sweep"], pr_curve_path)
    _plot_reliability(evaluation["reliability"], reliability_path)
    _plot_timeline(components, timeline_path)

    return {
        "recall_far": recall_far_path,
        "pr_curve": pr_curve_path,
        "reliability": reliability_path,
        "timeline": timeline_path,
    }


def _plot_recall_far(sweep: list[dict[str, float]], output_path: Path) -> None:
    far = np.asarray([row["far"] for row in sweep], dtype=float)
    recall = np.asarray([row["recall"] for row in sweep], dtype=float)
    order = np.argsort(far)
    plt.figure(figsize=(6, 4))
    plt.plot(far[order], recall[order], linewidth=2.0)
    plt.xlabel("False Alarm Rate")
    plt.ylabel("Recall")
    plt.title("Recall vs FAR")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_pr_curve(sweep: list[dict[str, float]], output_path: Path) -> None:
    recall = np.asarray([row["recall"] for row in sweep], dtype=float)
    precision = np.asarray([row["precision"] for row in sweep], dtype=float)
    order = np.argsort(recall)
    plt.figure(figsize=(6, 4))
    plt.plot(recall[order], precision[order], linewidth=2.0)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_reliability(reliability_rows: list[dict[str, float]], output_path: Path) -> None:
    confidence = np.asarray([row["confidence"] for row in reliability_rows], dtype=float)
    accuracy = np.asarray([row["accuracy"] for row in reliability_rows], dtype=float)
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
    plt.plot(confidence, accuracy, marker="o")
    plt.xlabel("Predicted anomaly probability")
    plt.ylabel("Observed anomaly rate")
    plt.title("Reliability Diagram")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_timeline(components: dict[str, list[float]], output_path: Path) -> None:
    labels = np.asarray(components["labels"], dtype=float)
    score_total = np.asarray(components["score_total"], dtype=float)
    score_pred = np.asarray(components["score_pred"], dtype=float)
    score_recon = np.asarray(components["score_recon"], dtype=float)
    score_cross = np.asarray(components["score_cross"], dtype=float)
    points = min(500, len(score_total))
    x = np.arange(points)
    plt.figure(figsize=(10, 5))
    plt.plot(x, score_total[:points], label="total", linewidth=2.0)
    plt.plot(x, score_pred[:points], label="pred", alpha=0.8)
    plt.plot(x, score_recon[:points], label="recon", alpha=0.8)
    plt.plot(x, score_cross[:points], label="cross", alpha=0.8)
    plt.fill_between(
        x, 0.0, labels[:points] * max(1e-6, score_total[:points].max()), alpha=0.15, label="anomaly"
    )
    plt.xlabel("Window index")
    plt.ylabel("Score")
    plt.title("Score Decomposition")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
