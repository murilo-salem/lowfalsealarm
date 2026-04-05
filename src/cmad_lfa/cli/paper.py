from __future__ import annotations

from cmad_lfa.cli.common import project_root
from cmad_lfa.paper.report import generate_portfolio_report


def main() -> None:
    root = project_root()
    generate_portfolio_report(
        runs_root=root / "runs",
        reports_root=root / "reports",
        papers_root=root / "papers",
    )


if __name__ == "__main__":
    main()
