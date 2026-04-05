from __future__ import annotations

import hydra

from cmad_lfa.cli.common import project_root, run_output_dir, to_plain_dict
from cmad_lfa.paper.report import generate_run_report

CONFIG_PATH = str(__import__("pathlib").Path(__file__).resolve().parents[3] / "configs")


@hydra.main(config_path=CONFIG_PATH, config_name="config", version_base=None)
def main(cfg: object) -> None:
    config = to_plain_dict(cfg)  # type: ignore[arg-type]
    run_dir = run_output_dir(config)
    root = project_root()
    generate_run_report(
        run_dir=run_dir,
        figures_dir=root / "reports" / "figures",
        tables_dir=root / "reports" / "tables",
    )


if __name__ == "__main__":
    main()
