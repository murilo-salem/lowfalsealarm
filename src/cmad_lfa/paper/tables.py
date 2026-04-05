from __future__ import annotations

from pathlib import Path

import pandas as pd

from cmad_lfa.utils.io import ensure_dir, load_json

MAIN_TABLE_COLUMNS = [
    "precision",
    "recall",
    "f1",
    "pr_auc",
    "roc_auc",
    "far",
    "event_precision",
    "event_recall",
    "event_f1",
    "mean_time_to_detection",
    "ece",
    "coverage_gap",
]


def generate_run_tables(run_dir: str | Path, output_dir: str | Path) -> dict[str, Path]:
    run_path = Path(run_dir)
    target_dir = ensure_dir(output_dir)
    evaluation = load_json(run_path / "evaluation.json")
    metrics = evaluation["metrics"]
    frame = pd.DataFrame([metrics], index=[run_path.name])[MAIN_TABLE_COLUMNS]
    csv_path = target_dir / f"{run_path.name}_main_metrics.csv"
    tex_path = target_dir / f"{run_path.name}_main_metrics.tex"
    frame.to_csv(csv_path)
    tex_path.write_text(_dataframe_to_latex(frame), encoding="utf-8")
    return {"csv": csv_path, "tex": tex_path}


def generate_aggregate_table(run_dirs: list[str | Path], output_dir: str | Path) -> Path:
    rows = []
    for run_dir in run_dirs:
        run_path = Path(run_dir)
        evaluation = load_json(run_path / "evaluation.json")
        config = load_json(run_path / "config.json")
        row = {
            "run": run_path.name,
            "dataset": config["data"]["name"],
            "model": config["model"]["name"],
            **evaluation["metrics"],
        }
        rows.append(row)
    frame = pd.DataFrame(rows)
    output_path = ensure_dir(output_dir) / "aggregate_metrics.csv"
    frame.to_csv(output_path, index=False)
    return output_path


def _dataframe_to_latex(frame: pd.DataFrame) -> str:
    columns = ["run", *frame.columns.tolist()]
    lines = [
        "\\begin{tabular}{" + "l" * len(columns) + "}",
        "\\toprule",
        " & ".join(columns) + " \\\\",
        "\\midrule",
    ]
    for index, row in frame.iterrows():
        values = [str(index)]
        for value in row.tolist():
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append(" & ".join(values) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)
