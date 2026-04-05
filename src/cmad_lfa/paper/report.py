from __future__ import annotations

from pathlib import Path

from cmad_lfa.paper.draft import generate_paper_draft
from cmad_lfa.paper.figures import generate_run_figures
from cmad_lfa.paper.tables import generate_aggregate_table, generate_run_tables
from cmad_lfa.utils.io import ensure_dir


def generate_run_report(
    run_dir: str | Path, figures_dir: str | Path, tables_dir: str | Path
) -> dict[str, Path]:
    return {
        **generate_run_figures(run_dir, figures_dir),
        **generate_run_tables(run_dir, tables_dir),
    }


def generate_portfolio_report(
    runs_root: str | Path, reports_root: str | Path, papers_root: str | Path
) -> dict[str, Path]:
    runs = sorted(path.parent for path in Path(runs_root).glob("*/evaluation.json"))
    figures_dir = ensure_dir(Path(reports_root) / "figures")
    tables_dir = ensure_dir(Path(reports_root) / "tables")
    aggregate_table = generate_aggregate_table(runs, tables_dir)
    draft_path = generate_paper_draft(runs, Path(papers_root) / "draft.md")
    for run_dir in runs:
        generate_run_report(run_dir, figures_dir, tables_dir)
    return {"aggregate_table": aggregate_table, "draft": draft_path}
