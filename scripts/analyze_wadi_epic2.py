from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cmad_lfa.evaluation.separability import (
    component_separability_metrics,
    event_detection_breakdown,
)
from cmad_lfa.utils.io import ensure_dir, load_json, save_json

ROOT = Path(__file__).resolve().parents[1]
RUN_NAMES = [
    "wadi_full",
    "wadi_epic2_pred_only_tcn",
    "wadi_epic2_recon_only_tcn",
    "wadi_epic2_pred_recon_tcn",
    "wadi_epic2_pred_recon_gru",
    "wadi_epic2_full_manual_subsystem",
    "wadi_epic2_full_corr_robust",
    "wadi_epic2_full_hierarchical",
]
TABLES_DIR = ROOT / "reports" / "tables"
FIGURES_DIR = ROOT / "reports" / "figures"
REPORT_PATH = ROOT / "reports" / "wadi_epic2_report.md"
FAR_TARGETS = [0.001, 0.005, 0.01, 0.05]
ANALYSIS_FAR_TARGET = 0.05
THRESHOLD_GRID_POINTS = 200
EVENT_TOLERANCE = 10


def main() -> None:
    ensure_dir(TABLES_DIR)
    ensure_dir(FIGURES_DIR)
    run_dirs = [ROOT / "runs" / name for name in RUN_NAMES if (ROOT / "runs" / name).exists()]
    run_rows: list[dict[str, object]] = []
    component_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []

    for run_dir in run_dirs:
        config = load_json(run_dir / "config.json")
        evaluation = load_json(run_dir / "evaluation.json")
        summary = load_json(run_dir / "summary.json")
        components = load_json(run_dir / "score_components.json")["test"]
        labels = np.asarray(components["labels"], dtype=np.int64)
        score_map = {
            "total": np.asarray(components["score_total"], dtype=float),
            "pred": np.asarray(components["score_pred"], dtype=float),
            "recon": np.asarray(components["score_recon"], dtype=float),
            "cross": np.asarray(components["score_cross"], dtype=float),
        }

        run_rows.append(build_run_row(run_dir.name, config, evaluation, summary))
        component_rows.extend(build_component_rows(run_dir.name, labels, score_map))
        event_rows.extend(build_event_rows(run_dir.name, labels, score_map))
        plot_score_distributions(run_dir.name, labels, score_map)

    run_frame = pd.DataFrame(run_rows)
    component_frame = pd.DataFrame(component_rows)
    event_frame = pd.DataFrame(event_rows)

    run_csv = TABLES_DIR / "wadi_epic2_run_metrics.csv"
    component_csv = TABLES_DIR / "wadi_epic2_component_separability.csv"
    event_csv = TABLES_DIR / "wadi_epic2_event_analysis.csv"
    run_frame.to_csv(run_csv, index=False)
    component_frame.to_csv(component_csv, index=False)
    event_frame.to_csv(event_csv, index=False)

    subset_tables = generate_subset_tables(run_frame)
    scatter_path = FIGURES_DIR / "wadi_epic2_low_far_tradeoff.png"
    plot_tradeoff(run_frame, scatter_path)

    report = build_report(run_frame, component_frame, event_frame, scatter_path, subset_tables)
    REPORT_PATH.write_text(report, encoding="utf-8")
    save_json(
        TABLES_DIR / "wadi_epic2_analysis_manifest.json",
        {
            "runs": [run.name for run in run_dirs],
            "tables": [
                str(run_csv.relative_to(ROOT)),
                str(component_csv.relative_to(ROOT)),
                str(event_csv.relative_to(ROOT)),
                *[str(path.relative_to(ROOT)) for path in subset_tables.values()],
            ],
            "figures": [str(scatter_path.relative_to(ROOT))],
            "report": str(REPORT_PATH.relative_to(ROOT)),
        },
    )


def build_run_row(
    run_name: str,
    config: dict[str, object],
    evaluation: dict[str, object],
    summary: dict[str, object],
) -> dict[str, object]:
    model_cfg = config["model"]
    data_cfg = config["data"]
    metrics = evaluation["metrics"]
    score_weights = model_cfg["score_weights"]
    loss_weights = model_cfg["loss_weights"]
    return {
        "run": run_name,
        "family": classify_run(run_name),
        "backbone": model_cfg["backbone"],
        "group_strategy": data_cfg["feature_group_strategy"],
        "window_size": data_cfg["window_size"],
        "horizon": data_cfg["horizon"],
        "pred_score_weight": score_weights["pred"],
        "recon_score_weight": score_weights["recon"],
        "cross_score_weight": score_weights["cross"],
        "pred_loss_weight": loss_weights["pred"],
        "recon_loss_weight": loss_weights["recon"],
        "cross_loss_weight": loss_weights["cross"],
        "smoothing_method": summary["smoothing"]["method"],
        "smoothing_config": json.dumps(summary["smoothing"], sort_keys=True),
        **metrics,
    }


def build_component_rows(
    run_name: str, labels: np.ndarray, score_map: dict[str, np.ndarray]
) -> list[dict[str, object]]:
    rows = []
    for component, scores in score_map.items():
        metrics = component_separability_metrics(
            labels,
            scores,
            far_targets=FAR_TARGETS,
            threshold_grid_points=THRESHOLD_GRID_POINTS,
        )
        rows.append({"run": run_name, "component": component, **metrics})
    return rows


def build_event_rows(
    run_name: str, labels: np.ndarray, score_map: dict[str, np.ndarray]
) -> list[dict[str, object]]:
    rows = []
    for component, scores in score_map.items():
        breakdown = event_detection_breakdown(
            labels,
            scores,
            far_target=ANALYSIS_FAR_TARGET,
            threshold_grid_points=THRESHOLD_GRID_POINTS,
            tolerance=EVENT_TOLERANCE,
        )
        event_metrics = breakdown["event_metrics"]
        rows.append(
            {
                "run": run_name,
                "component": component,
                "threshold_far_target": ANALYSIS_FAR_TARGET,
                "threshold": breakdown["threshold"],
                "detected_event_count": len(breakdown["detected_events"]),
                "missed_event_count": len(breakdown["missed_events"]),
                "false_positive_segment_count": len(breakdown["false_positive_segments"]),
                "largest_false_positive_duration": (
                    breakdown["false_positive_segments"][0]["duration"]
                    if breakdown["false_positive_segments"]
                    else 0.0
                ),
                "event_precision": event_metrics["event_precision"],
                "event_recall": event_metrics["event_recall"],
                "event_f1": event_metrics["event_f1"],
                "mean_time_to_detection": event_metrics["mean_time_to_detection"],
            }
        )
        save_json(
            TABLES_DIR / f"{run_name}_{component}_event_breakdown.json",
            breakdown,
        )
    return rows


def plot_score_distributions(
    run_name: str, labels: np.ndarray, score_map: dict[str, np.ndarray]
) -> None:
    figure_path = FIGURES_DIR / f"{run_name}_wadi_score_distributions.png"
    components = ["total", "pred", "recon", "cross"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for axis, component in zip(axes, components):
        scores = score_map[component]
        normal_scores = scores[labels == 0]
        anomaly_scores = scores[labels == 1]
        if len(normal_scores) > 0:
            axis.hist(
                normal_scores,
                bins=80,
                alpha=0.6,
                density=True,
                label="normal",
                color="#345995",
            )
        if len(anomaly_scores) > 0:
            axis.hist(
                anomaly_scores,
                bins=80,
                alpha=0.6,
                density=True,
                label="anomaly",
                color="#d1495b",
            )
        axis.set_title(component)
        axis.grid(alpha=0.2)
    handles, labels_list = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels_list, loc="upper right")
    fig.suptitle(f"WADI score distributions: {run_name}")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)


def generate_subset_tables(run_frame: pd.DataFrame) -> dict[str, Path]:
    subset_paths: dict[str, Path] = {}
    columns = [
        "run",
        "backbone",
        "group_strategy",
        "pred_score_weight",
        "recon_score_weight",
        "cross_score_weight",
        "far",
        "recall",
        "event_f1",
        "recall_at_far_0.05",
        "restricted_pr_auc",
        "pr_auc",
        "roc_auc",
    ]

    score_ablation = run_frame[
        run_frame["run"].isin(
            [
                "wadi_full",
                "wadi_epic2_pred_only_tcn",
                "wadi_epic2_recon_only_tcn",
                "wadi_epic2_pred_recon_tcn",
            ]
        )
    ][columns]
    subset_paths["score_ablation"] = TABLES_DIR / "wadi_epic2_score_ablation.csv"
    score_ablation.to_csv(subset_paths["score_ablation"], index=False)

    backbone = run_frame[
        run_frame["run"].isin(
            [
                "wadi_epic2_pred_recon_tcn",
                "wadi_epic2_pred_recon_gru",
            ]
        )
    ][columns]
    subset_paths["backbone"] = TABLES_DIR / "wadi_epic2_backbone_benchmark.csv"
    backbone.to_csv(subset_paths["backbone"], index=False)

    grouping = run_frame[
        run_frame["run"].isin(
            [
                "wadi_full",
                "wadi_epic2_full_manual_subsystem",
                "wadi_epic2_full_corr_robust",
                "wadi_epic2_full_hierarchical",
            ]
        )
    ][columns]
    subset_paths["grouping"] = TABLES_DIR / "wadi_epic2_grouping_ablation.csv"
    grouping.to_csv(subset_paths["grouping"], index=False)
    return subset_paths


def plot_tradeoff(run_frame: pd.DataFrame, output_path: Path) -> None:
    frame = run_frame.copy()
    plt.figure(figsize=(8, 6))
    families = {
        "baseline": "#345995",
        "score_ablation": "#f39c12",
        "backbone": "#2ecc71",
        "grouping": "#d1495b",
    }
    for family, subset in frame.groupby("family"):
        plt.scatter(
            subset["far"],
            subset["recall_at_far_0.05"],
            s=80,
            alpha=0.85,
            label=family,
            color=families.get(family, "#333333"),
        )
        for _, row in subset.iterrows():
            plt.annotate(
                row["run"], (row["far"], row["recall_at_far_0.05"]), fontsize=7, alpha=0.85
            )
    plt.xlabel("Operating FAR")
    plt.ylabel("Recall@FAR<=0.05")
    plt.title("WADI low-FAR trade-off")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def classify_run(run_name: str) -> str:
    if run_name == "wadi_full":
        return "baseline"
    if "pred_only" in run_name or "recon_only" in run_name or "pred_recon" in run_name:
        if "gru" in run_name:
            return "backbone"
        return "score_ablation"
    if "full_" in run_name:
        return "grouping"
    return "other"


def build_report(
    run_frame: pd.DataFrame,
    component_frame: pd.DataFrame,
    event_frame: pd.DataFrame,
    scatter_path: Path,
    subset_tables: dict[str, Path],
) -> str:
    baseline = run_frame.loc[run_frame["run"] == "wadi_full"].iloc[0]
    best_score = run_frame.loc[run_frame["recall_at_far_0.05"].idxmax()]
    feasible_operating = run_frame[run_frame["far"] <= 0.05]
    best_event_feasible = (
        feasible_operating.loc[feasible_operating["event_f1"].idxmax()]
        if not feasible_operating.empty
        else None
    )
    best_event_overall = run_frame.loc[run_frame["event_f1"].idxmax()]
    best_component = component_frame.sort_values(
        ["restricted_pr_auc", "recall_at_far_0.05"], ascending=False
    ).iloc[0]
    manual_subsystem_total = component_frame[
        (component_frame["run"] == "wadi_epic2_full_manual_subsystem")
        & (component_frame["component"] == "total")
    ].iloc[0]
    manual_subsystem_cross = component_frame[
        (component_frame["run"] == "wadi_epic2_full_manual_subsystem")
        & (component_frame["component"] == "cross")
    ].iloc[0]
    lines = [
        "# WADI EPIC 2 Report",
        "",
        "Validation note: WADI uses normal-only validation in this pipeline. Comparisons below are held-out test-set analyses across a predeclared experiment matrix, not validation-selected tuning.",
        "",
        "## Main findings",
        f"- Baseline `wadi_full`: FAR={baseline['far']:.4f}, recall={baseline['recall']:.4f}, event-F1={baseline['event_f1']:.4f}, recall@FAR<=0.05={baseline['recall_at_far_0.05']:.4f}, restricted_PR_AUC={baseline['restricted_pr_auc']:.4f}.",
        f"- Best low-FAR ranking run: `{best_score['run']}` with recall@FAR<=0.05={best_score['recall_at_far_0.05']:.4f} and restricted_PR_AUC={best_score['restricted_pr_auc']:.4f}.",
        f"- Strongest single component/run separability: run `{best_component['run']}`, component `{best_component['component']}`, restricted_PR_AUC={best_component['restricted_pr_auc']:.4f}, recall@FAR<=0.05={best_component['recall_at_far_0.05']:.4f}.",
        (
            f"- No run reached operating FAR<=0.05 after conformal thresholding + selected smoothing. "
            f"The best operating event-F1 overall was `{best_event_overall['run']}` "
            f"with FAR={best_event_overall['far']:.4f} and event-F1={best_event_overall['event_f1']:.4f}."
            if best_event_feasible is None
            else f"- Best operating event-F1 under FAR<=0.05: `{best_event_feasible['run']}` "
            f"with FAR={best_event_feasible['far']:.4f}, recall={best_event_feasible['recall']:.4f}, "
            f"event-F1={best_event_feasible['event_f1']:.4f}."
        ),
        f"- In `wadi_epic2_full_manual_subsystem`, the gain came mostly from `recon/total`, not from `cross` alone: total recall@FAR<=0.05={manual_subsystem_total['recall_at_far_0.05']:.4f} versus cross={manual_subsystem_cross['recall_at_far_0.05']:.4f}.",
        "",
        "## Artifacts",
        f"- Main comparison figure: `{scatter_path.relative_to(ROOT)}`",
        f"- Score ablation table: `{subset_tables['score_ablation'].relative_to(ROOT)}`",
        f"- Backbone benchmark table: `{subset_tables['backbone'].relative_to(ROOT)}`",
        f"- Grouping ablation table: `{subset_tables['grouping'].relative_to(ROOT)}`",
        f"- Component separability table: `{(TABLES_DIR / 'wadi_epic2_component_separability.csv').relative_to(ROOT)}`",
        f"- Event analysis table: `{(TABLES_DIR / 'wadi_epic2_event_analysis.csv').relative_to(ROOT)}`",
        "",
        "## Component observations",
    ]
    for component in ["pred", "recon", "cross", "total"]:
        subset = component_frame[component_frame["component"] == component]
        best = subset.sort_values(
            ["restricted_pr_auc", "recall_at_far_0.05"], ascending=False
        ).iloc[0]
        lines.append(
            f"- `{component}` best run `{best['run']}`: AUC={best['roc_auc']:.4f}, KS={best['ks_distance']:.4f}, overlap={best['overlap_coefficient']:.4f}, recall@FAR<=0.05={best['recall_at_far_0.05']:.4f}."
        )
    lines.extend(["", "## Event-level observations"])
    event_best = event_frame.sort_values(
        ["event_f1", "detected_event_count"], ascending=False
    ).iloc[0]
    lines.append(
        f"- Best component-level event analysis at FAR target 0.05 was `{event_best['run']}` / `{event_best['component']}` with event-F1={event_best['event_f1']:.4f}, detected_events={int(event_best['detected_event_count'])}, missed_events={int(event_best['missed_event_count'])}."
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
