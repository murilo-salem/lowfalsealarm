from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cmad_lfa.datasets import DataModule
from cmad_lfa.evaluation import evaluate_model
from cmad_lfa.evaluation.separability import matched_far_metrics
from cmad_lfa.models import build_model
from cmad_lfa.training.engine import load_trained_model
from cmad_lfa.utils.io import ensure_dir, load_json, save_json

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
TABLES_DIR = ROOT / "reports" / "tables"
FIGURES_DIR = ROOT / "reports" / "figures"
REPORT_PATH = ROOT / "reports" / "paper_final_suite_report.md"

DATASETS = ["SMAP", "MSL", "SWaT", "WADI"]
SEEDS = [42, 1337, 2025]
MAIN_MODEL_SPECS = [
    {"alias": "gru_forecaster", "display": "GRU Forecaster"},
    {"alias": "temporal_autoencoder", "display": "Temporal Autoencoder"},
    {"alias": "cmad_full", "display": "CMAD-LFA"},
]
EXISTING_MAIN_RUNS = {
    ("SMAP", "cmad_full", 42): "smap_full",
    ("MSL", "cmad_full", 42): "msl_full",
    ("SWaT", "cmad_full", 42): "swat_full",
    ("WADI", "cmad_full", 42): "wadi_full",
}
WADI_CASE_STUDY_RUNS = [
    "wadi_full",
    "wadi_epic2_pred_only_tcn",
    "wadi_epic2_recon_only_tcn",
    "wadi_epic2_pred_recon_tcn",
    "wadi_epic2_pred_recon_gru",
    "wadi_epic2_full_manual_subsystem",
]
MATCHED_FAR_BUDGETS = [0.01, 0.05]
CALIBRATION_METHODS = ["fixed", "split", "rolling"]
CALIBRATION_TARGETS = [0.01, 0.05]
DROPOUT_RATES = [0.0, 0.05, 0.10, 0.20]
KEY_METRICS = [
    "far",
    "recall_at_far_0.01",
    "recall_at_far_0.05",
    "restricted_pr_auc",
    "event_f1",
    "mean_time_to_detection",
    "pr_auc",
]
RANK_METRICS = ["pr_auc", "recall_at_far_0.05", "restricted_pr_auc"]
DISPLAY_NAMES = {spec["alias"]: spec["display"] for spec in MAIN_MODEL_SPECS}


def main() -> None:
    ensure_dir(TABLES_DIR)
    ensure_dir(FIGURES_DIR)

    main_raw = build_main_seed_frame()
    main_summary = summarize_metrics(
        main_raw, ["dataset", "model_alias", "model_display"], KEY_METRICS
    )
    save_frame(main_raw, TABLES_DIR / "paper_main_seed_runs.csv")
    save_frame(main_summary, TABLES_DIR / "paper_main_cross_dataset_low_far.csv")
    save_frame(
        format_summary(main_summary, KEY_METRICS),
        TABLES_DIR / "paper_main_cross_dataset_low_far_formatted.csv",
    )

    rank_frame = build_rank_frame(main_summary)
    save_frame(rank_frame, TABLES_DIR / "paper_ranking_inversion_ranks.csv")
    rank_figure = FIGURES_DIR / "paper_ranking_inversion.png"
    plot_ranking_inversion(rank_frame, rank_figure)

    calibration_frame = run_calibration_ablation()
    save_frame(calibration_frame, TABLES_DIR / "paper_calibration_ablation.csv")

    wadi_case_study = build_wadi_case_study()
    save_frame(wadi_case_study, TABLES_DIR / "paper_wadi_case_study.csv")
    wadi_components = build_wadi_case_study_components()
    save_frame(wadi_components, TABLES_DIR / "paper_wadi_case_study_components.csv")

    cross_utility = build_cross_utility_table()
    save_frame(cross_utility, TABLES_DIR / "paper_cross_utility_by_domain.csv")

    matched_far_raw, matched_far_summary = build_matched_far_tables(main_raw)
    save_frame(matched_far_raw, TABLES_DIR / "paper_matched_far_raw.csv")
    save_frame(matched_far_summary, TABLES_DIR / "paper_matched_far_summary.csv")

    robustness_frame = run_sensor_dropout_robustness()
    save_frame(robustness_frame, TABLES_DIR / "paper_sensor_dropout_robustness.csv")

    wadi_sweep = build_wadi_horizon_window_sweep()
    save_frame(wadi_sweep, TABLES_DIR / "paper_wadi_horizon_window_sweep.csv")

    report = build_report(
        main_summary=main_summary,
        rank_frame=rank_frame,
        calibration_frame=calibration_frame,
        wadi_case_study=wadi_case_study,
        cross_utility=cross_utility,
        matched_far_summary=matched_far_summary,
        robustness_frame=robustness_frame,
        wadi_sweep=wadi_sweep,
        rank_figure=rank_figure,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    save_json(
        TABLES_DIR / "paper_final_suite_manifest.json",
        {
            "tables": [
                "paper_main_seed_runs.csv",
                "paper_main_cross_dataset_low_far.csv",
                "paper_main_cross_dataset_low_far_formatted.csv",
                "paper_ranking_inversion_ranks.csv",
                "paper_calibration_ablation.csv",
                "paper_wadi_case_study.csv",
                "paper_wadi_case_study_components.csv",
                "paper_cross_utility_by_domain.csv",
                "paper_matched_far_raw.csv",
                "paper_matched_far_summary.csv",
                "paper_sensor_dropout_robustness.csv",
                "paper_wadi_horizon_window_sweep.csv",
            ],
            "figures": [str(rank_figure.relative_to(ROOT))],
            "report": str(REPORT_PATH.relative_to(ROOT)),
        },
    )


def build_main_seed_frame() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for spec in MAIN_MODEL_SPECS:
            alias = str(spec["alias"])
            for seed in SEEDS:
                run_name = resolve_main_run_name(dataset, alias, seed)
                run_dir = RUNS_DIR / run_name
                if not run_dir.exists():
                    raise FileNotFoundError(f"Missing main run: {run_name}")
                payload = load_run_payload(run_dir)
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "run": run_name,
                        "model_alias": alias,
                        "model_display": str(spec["display"]),
                        **payload["evaluation"]["metrics"],
                    }
                )
    return pd.DataFrame(rows)


def build_rank_frame(summary_frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset, subset in summary_frame.groupby("dataset", sort=False):
        metric_ranks: dict[str, dict[str, int]] = {}
        for metric in RANK_METRICS:
            ordered = subset.sort_values(f"{metric}_mean", ascending=False).reset_index(drop=True)
            metric_ranks[metric] = {
                row["model_alias"]: int(rank + 1)
                for rank, (_, row) in enumerate(ordered.iterrows())
            }
        for _, row in subset.iterrows():
            rows.append(
                {
                    "dataset": dataset,
                    "model_alias": row["model_alias"],
                    "model_display": row["model_display"],
                    **{
                        f"rank_{metric}": metric_ranks[metric][row["model_alias"]]
                        for metric in RANK_METRICS
                    },
                    "delta_pr_to_low_far": metric_ranks["pr_auc"][row["model_alias"]]
                    - metric_ranks["recall_at_far_0.05"][row["model_alias"]],
                    "delta_pr_to_restricted_pr": metric_ranks["pr_auc"][row["model_alias"]]
                    - metric_ranks["restricted_pr_auc"][row["model_alias"]],
                }
            )
    return pd.DataFrame(rows)


def plot_ranking_inversion(rank_frame: pd.DataFrame, output_path: Path) -> None:
    datasets = list(rank_frame["dataset"].drop_duplicates())
    models = [spec["alias"] for spec in MAIN_MODEL_SPECS]
    colors = {
        "gru_forecaster": "#345995",
        "temporal_autoencoder": "#e67e22",
        "cmad_full": "#d1495b",
    }
    x_positions = np.arange(len(RANK_METRICS))
    labels = ["PR-AUC", "Recall@FAR<=0.05", "Restricted PR-AUC"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    axes = axes.flatten()
    for axis, dataset in zip(axes, datasets, strict=True):
        subset = rank_frame[rank_frame["dataset"] == dataset].set_index("model_alias")
        for model_alias in models:
            row = subset.loc[model_alias]
            ranks = [row[f"rank_{metric}"] for metric in RANK_METRICS]
            axis.plot(
                x_positions,
                ranks,
                marker="o",
                linewidth=2.0,
                color=colors[model_alias],
                label=DISPLAY_NAMES[model_alias],
            )
            axis.text(
                x_positions[0] - 0.05,
                ranks[0],
                DISPLAY_NAMES[model_alias],
                ha="right",
                va="center",
                fontsize=8,
            )
            axis.text(
                x_positions[-1] + 0.05,
                ranks[-1],
                DISPLAY_NAMES[model_alias],
                ha="left",
                va="center",
                fontsize=8,
            )
        axis.set_xticks(x_positions, labels)
        axis.set_title(dataset)
        axis.set_ylim(len(models) + 0.3, 0.7)
        axis.grid(alpha=0.2)
    handles, labels_list = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels_list, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Ranking inversion under low-FAR metrics", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_calibration_ablation() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        base_run = analysis_base_run_name(dataset)
        cfg, datamodule, model = prepare_loaded_run(base_run)
        for target_far in CALIBRATION_TARGETS:
            for method in CALIBRATION_METHODS:
                tag = f"paper_calibration_{dataset.lower()}_{method}_a{alpha_tag(target_far)}"
                output_dir = RUNS_DIR / tag
                evaluation = ensure_evaluation(
                    output_dir=output_dir,
                    config=cfg,
                    datamodule=datamodule,
                    model=model,
                    model_updates={"calibration": {"method": method, "alpha": float(target_far)}},
                    eval_updates={},
                )
                metrics = evaluation["metrics"]
                rows.append(
                    {
                        "dataset": dataset,
                        "run": tag,
                        "method": method,
                        "target_far": target_far,
                        "empirical_far": metrics["far"],
                        "coverage_gap": metrics["coverage_gap"],
                        "recall": metrics["recall"],
                        "event_f1": metrics["event_f1"],
                        "mean_time_to_detection": metrics["mean_time_to_detection"],
                    }
                )
    return pd.DataFrame(rows)


def build_wadi_case_study() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run_name in WADI_CASE_STUDY_RUNS:
        payload = load_run_payload(RUNS_DIR / run_name)
        cfg = payload["config"]
        metrics = payload["evaluation"]["metrics"]
        rows.append(
            {
                "run": run_name,
                "backbone": cfg["model"]["backbone"],
                "group_strategy": cfg["data"]["feature_group_strategy"],
                "pred_score_weight": cfg["model"]["score_weights"]["pred"],
                "recon_score_weight": cfg["model"]["score_weights"]["recon"],
                "cross_score_weight": cfg["model"]["score_weights"]["cross"],
                "far": metrics["far"],
                "recall": metrics["recall"],
                "event_f1": metrics["event_f1"],
                "pr_auc": metrics["pr_auc"],
                "recall_at_far_0.05": metrics["recall_at_far_0.05"],
                "restricted_pr_auc": metrics["restricted_pr_auc"],
            }
        )
    return pd.DataFrame(rows)


def build_wadi_case_study_components() -> pd.DataFrame:
    source = ROOT / "reports" / "tables" / "wadi_epic2_component_separability.csv"
    if not source.exists():
        raise FileNotFoundError(source)
    frame = pd.read_csv(source)
    return frame[frame["run"].isin(WADI_CASE_STUDY_RUNS)].copy()


def build_cross_utility_table() -> pd.DataFrame:
    pairs = [
        ("SMAP", "paper_cross_smap_pred_recon_tcn_seed42", "smap_full", "correlation"),
        ("MSL", "paper_cross_msl_pred_recon_tcn_seed42", "msl_full", "correlation"),
        ("SWaT", "paper_cross_swat_pred_recon_tcn_seed42", "swat_full", "manual"),
        (
            "WADI",
            "wadi_epic2_pred_recon_tcn",
            "wadi_epic2_full_manual_subsystem",
            "manual_subsystem",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for dataset, pred_run, full_run, grouping in pairs:
        pred_metrics = load_run_payload(RUNS_DIR / pred_run)["evaluation"]["metrics"]
        full_metrics = load_run_payload(RUNS_DIR / full_run)["evaluation"]["metrics"]
        rows.append(
            {
                "dataset": dataset,
                "grouping_for_full": grouping,
                "pred_recon_run": pred_run,
                "full_run": full_run,
                "pred_recon_far": pred_metrics["far"],
                "full_far": full_metrics["far"],
                "delta_far": full_metrics["far"] - pred_metrics["far"],
                "pred_recon_recall_at_far_0.05": pred_metrics["recall_at_far_0.05"],
                "full_recall_at_far_0.05": full_metrics["recall_at_far_0.05"],
                "delta_recall_at_far_0.05": full_metrics["recall_at_far_0.05"]
                - pred_metrics["recall_at_far_0.05"],
                "pred_recon_restricted_pr_auc": pred_metrics["restricted_pr_auc"],
                "full_restricted_pr_auc": full_metrics["restricted_pr_auc"],
                "delta_restricted_pr_auc": full_metrics["restricted_pr_auc"]
                - pred_metrics["restricted_pr_auc"],
                "pred_recon_event_f1": pred_metrics["event_f1"],
                "full_event_f1": full_metrics["event_f1"],
                "delta_event_f1": full_metrics["event_f1"] - pred_metrics["event_f1"],
            }
        )
    return pd.DataFrame(rows)


def build_matched_far_tables(main_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for row in main_raw.itertuples(index=False):
        components = load_json(RUNS_DIR / row.run / "score_components.json")["test"]
        labels = np.asarray(components["labels"], dtype=np.int64)
        scores = np.asarray(components["score_total"], dtype=float)
        for budget in MATCHED_FAR_BUDGETS:
            metrics = matched_far_metrics(
                labels,
                scores,
                far_target=budget,
                threshold_grid_points=200,
                tolerance=10,
            )
            rows.append(
                {
                    "dataset": row.dataset,
                    "seed": row.seed,
                    "run": row.run,
                    "model_alias": row.model_alias,
                    "model_display": row.model_display,
                    **metrics,
                }
            )
    raw = pd.DataFrame(rows)
    summary = summarize_metrics(
        raw,
        ["dataset", "model_alias", "model_display", "target_far"],
        [
            "empirical_far",
            "recall",
            "event_f1",
            "mean_time_to_detection",
            "precision",
            "f1",
        ],
    )
    return raw, summary


def run_sensor_dropout_robustness() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        base_run = analysis_base_run_name(dataset)
        cfg, datamodule, model = prepare_loaded_run(base_run)
        baseline: dict[str, float] | None = None
        for rate in DROPOUT_RATES:
            tag = f"paper_dropout_{dataset.lower()}_r{rate_tag(rate)}"
            output_dir = RUNS_DIR / tag
            evaluation = ensure_evaluation(
                output_dir=output_dir,
                config=cfg,
                datamodule=datamodule,
                model=model,
                model_updates={},
                eval_updates={
                    "test_channel_dropout_rate": float(rate),
                    "test_channel_dropout_seed": 42,
                },
            )
            metrics = evaluation["metrics"]
            current = {
                "dataset": dataset,
                "run": tag,
                "dropout_rate": rate,
                "far": metrics["far"],
                "recall_at_far_0.05": metrics["recall_at_far_0.05"],
                "event_f1": metrics["event_f1"],
                "mean_time_to_detection": metrics["mean_time_to_detection"],
            }
            if baseline is None:
                baseline = current
            current["delta_recall_at_far_0.05"] = (
                current["recall_at_far_0.05"] - baseline["recall_at_far_0.05"]
            )
            current["delta_event_f1"] = current["event_f1"] - baseline["event_f1"]
            rows.append(current)
    return pd.DataFrame(rows)


def build_wadi_horizon_window_sweep() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    mapping = {
        "wadi_epic2_pred_recon_gru": ("pred_recon_gru", 1, 128),
        "wadi_epic2_full_manual_subsystem": ("full_manual_subsystem", 1, 128),
    }
    for horizon in [1, 3, 5]:
        for window in [64, 128, 256]:
            mapping[f"paper_wadi_pred_recon_gru_h{horizon}_w{window}"] = (
                "pred_recon_gru",
                horizon,
                window,
            )
            mapping[f"paper_wadi_full_manual_subsystem_h{horizon}_w{window}"] = (
                "full_manual_subsystem",
                horizon,
                window,
            )
    for run_name, (family, horizon, window) in mapping.items():
        run_dir = RUNS_DIR / run_name
        if not run_dir.exists():
            continue
        payload = load_run_payload(run_dir)
        metrics = payload["evaluation"]["metrics"]
        rows.append(
            {
                "run": run_name,
                "family": family,
                "horizon": horizon,
                "window_size": window,
                "far": metrics["far"],
                "recall_at_far_0.05": metrics["recall_at_far_0.05"],
                "restricted_pr_auc": metrics["restricted_pr_auc"],
                "event_f1": metrics["event_f1"],
                "mean_time_to_detection": metrics["mean_time_to_detection"],
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["family", "horizon", "window_size"]).reset_index(drop=True)
    return frame


def build_report(
    main_summary: pd.DataFrame,
    rank_frame: pd.DataFrame,
    calibration_frame: pd.DataFrame,
    wadi_case_study: pd.DataFrame,
    cross_utility: pd.DataFrame,
    matched_far_summary: pd.DataFrame,
    robustness_frame: pd.DataFrame,
    wadi_sweep: pd.DataFrame,
    rank_figure: Path,
) -> str:
    best_main = main_summary.sort_values("recall_at_far_0.05_mean", ascending=False).iloc[0]
    worst_main = main_summary.sort_values("far_mean", ascending=True).iloc[0]
    inversion_count = int((rank_frame["delta_pr_to_low_far"] != 0).sum())
    calibration_best = (
        calibration_frame.sort_values(["target_far", "empirical_far"])
        .groupby(["dataset", "target_far"], as_index=False)
        .first()
    )
    wadi_best = wadi_case_study.sort_values("recall_at_far_0.05", ascending=False).iloc[0]
    cross_best = cross_utility.sort_values("delta_recall_at_far_0.05", ascending=False).iloc[0]
    cross_worst = cross_utility.sort_values("delta_recall_at_far_0.05", ascending=True).iloc[0]
    matched_best = matched_far_summary.sort_values("event_f1_mean", ascending=False).iloc[0]
    dropout_worst = robustness_frame.sort_values("delta_recall_at_far_0.05").iloc[0]
    lines = [
        "# Final Paper Experiment Report",
        "",
        "## Cross-dataset low-FAR table",
        f"- Highest mean recall@FAR<=0.05 in the seeded main table: `{best_main['dataset']} / {best_main['model_display']}` = {best_main['recall_at_far_0.05_mean']:.4f} +/- {best_main['recall_at_far_0.05_std']:.4f}.",
        f"- Lowest operating FAR in the seeded main table: `{worst_main['dataset']} / {worst_main['model_display']}` = {worst_main['far_mean']:.4f} +/- {worst_main['far_std']:.4f}.",
        "",
        "## Ranking inversion",
        f"- Figure: `{rank_figure.relative_to(ROOT)}`.",
        f"- Non-zero PR-AUC to low-FAR rank inversions: {inversion_count} model-dataset pairs.",
        "",
        "## Calibration ablation",
        "- Fixed threshold, split conformal, and rolling conformal were compared on the same checkpoints for target FAR budgets 0.01 and 0.05.",
    ]
    for row in calibration_best.itertuples(index=False):
        lines.append(
            f"- Best empirical FAR control at target {row.target_far:.2f} on {row.dataset}: `{row.method}` with empirical FAR={row.empirical_far:.4f}, recall={row.recall:.4f}, event-F1={row.event_f1:.4f}."
        )
    lines.extend(
        [
            "",
            "## WADI separability case study",
            f"- Best WADI case-study run by recall@FAR<=0.05: `{wadi_best['run']}` = {wadi_best['recall_at_far_0.05']:.4f}, restricted_PR_AUC={wadi_best['restricted_pr_auc']:.4f}.",
            "",
            "## Cross utility by domain",
            f"- Largest positive delta from adding cross: {cross_best['dataset']} ({cross_best['delta_recall_at_far_0.05']:+.4f} recall@FAR<=0.05, {cross_best['delta_restricted_pr_auc']:+.4f} restricted_PR_AUC).",
            f"- Largest negative delta from adding cross: {cross_worst['dataset']} ({cross_worst['delta_recall_at_far_0.05']:+.4f} recall@FAR<=0.05, {cross_worst['delta_restricted_pr_auc']:+.4f} restricted_PR_AUC).",
            "",
            "## Matched-FAR comparison",
            f"- Best matched-FAR event-F1 entry: `{matched_best['dataset']} / {matched_best['model_display']} @ FAR={matched_best['target_far']:.2f}` = {matched_best['event_f1_mean']:.4f}.",
            "",
            "## Sensor dropout robustness",
            f"- Largest degradation in recall@FAR<=0.05 under channel dropout: `{dropout_worst['dataset']} @ {dropout_worst['dropout_rate']:.0%}` = {dropout_worst['delta_recall_at_far_0.05']:+.4f}.",
            "",
            "## WADI horizon/window sweep",
        ]
    )
    if wadi_sweep.empty:
        lines.append("- No WADI horizon/window sweep runs were found.")
    else:
        best_sweep = wadi_sweep.sort_values("restricted_pr_auc", ascending=False).iloc[0]
        lines.append(
            "- Sweep note: these runs used a reduced training budget and are intended as sensitivity analysis, not as a new main-table model selection protocol."
        )
        lines.append(
            f"- Best WADI sweep configuration by restricted_PR_AUC: `{best_sweep['family']}` with horizon={int(best_sweep['horizon'])}, window={int(best_sweep['window_size'])}, restricted_PR_AUC={best_sweep['restricted_pr_auc']:.4f}, recall@FAR<=0.05={best_sweep['recall_at_far_0.05']:.4f}."
        )
    return "\n".join(lines) + "\n"


def prepare_loaded_run(run_name: str) -> tuple[dict[str, Any], DataModule, Any]:
    run_dir = RUNS_DIR / run_name
    cfg = load_json(run_dir / "config.json")
    datamodule = DataModule(cfg["data"], cfg["runtime"]).prepare()
    model = build_model(
        cfg["model"],
        feature_dim=datamodule.feature_dim,
        feature_groups=datamodule.feature_groups,
        window_size=int(cfg["data"]["window_size"]),
    )
    checkpoint = next(
        path for path in [run_dir / "best_model.pt", run_dir / "best_model.pkl"] if path.exists()
    )
    model = load_trained_model(model, checkpoint)
    return cfg, datamodule, model


def ensure_evaluation(
    output_dir: Path,
    config: dict[str, Any],
    datamodule: DataModule,
    model: Any,
    model_updates: dict[str, Any],
    eval_updates: dict[str, Any],
) -> dict[str, Any]:
    evaluation_path = output_dir / "evaluation.json"
    if evaluation_path.exists():
        return load_json(evaluation_path)
    cfg = copy.deepcopy(config)
    deep_update(cfg["model"], model_updates)
    deep_update(cfg["eval"], eval_updates)
    cfg["experiment"]["name"] = output_dir.name
    cfg["experiment"]["output_dir"] = str(output_dir.relative_to(ROOT))
    ensure_dir(output_dir)
    save_json(output_dir / "config.json", cfg)
    artifacts = evaluate_model(
        model=model,
        datamodule=datamodule,
        model_cfg=cfg["model"],
        eval_cfg=cfg["eval"],
        runtime_cfg=cfg["runtime"],
        output_dir=str(output_dir),
    )
    save_json(
        output_dir / "summary.json",
        {
            "metrics": artifacts.metrics,
            "smoothing": artifacts.smoothing,
            "threshold": artifacts.threshold,
        },
    )
    return load_json(evaluation_path)


def deep_update(target: dict[str, Any], updates: dict[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = value


def summarize_metrics(
    frame: pd.DataFrame,
    group_cols: list[str],
    metrics: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, subset in frame.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {column: value for column, value in zip(group_cols, keys, strict=True)}
        row["count"] = len(subset)
        for metric in metrics:
            values = subset[metric].to_numpy(dtype=float)
            finite = values[~np.isnan(values)]
            if len(finite) == 0:
                row[f"{metric}_mean"] = float("nan")
                row[f"{metric}_std"] = float("nan")
            else:
                row[f"{metric}_mean"] = float(finite.mean())
                row[f"{metric}_std"] = float(finite.std(ddof=0))
        rows.append(row)
    return pd.DataFrame(rows)


def format_summary(frame: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        formatted = {
            "dataset": row["dataset"],
            "model_display": row["model_display"],
            "count": row["count"],
        }
        for metric in metrics:
            formatted[metric] = f"{row[f'{metric}_mean']:.4f} +/- {row[f'{metric}_std']:.4f}"
        rows.append(formatted)
    return pd.DataFrame(rows)


def resolve_main_run_name(dataset: str, alias: str, seed: int) -> str:
    if (dataset, alias, seed) in EXISTING_MAIN_RUNS:
        return EXISTING_MAIN_RUNS[(dataset, alias, seed)]
    return f"paper_main_{dataset.lower()}_{alias}_seed{seed}"


def analysis_base_run_name(dataset: str) -> str:
    return f"paper_main_{dataset.lower()}_cmad_full_seed1337"


def load_run_payload(run_dir: Path) -> dict[str, Any]:
    return {
        "config": load_json(run_dir / "config.json"),
        "evaluation": load_json(run_dir / "evaluation.json"),
        "summary": load_json(run_dir / "summary.json"),
    }


def save_frame(frame: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    frame.to_csv(path, index=False)


def alpha_tag(alpha: float) -> str:
    return str(alpha).replace(".", "")


def rate_tag(rate: float) -> str:
    return f"{round(rate * 100):02d}"


if __name__ == "__main__":
    main()
