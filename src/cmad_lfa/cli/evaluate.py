from __future__ import annotations

from pathlib import Path

import hydra

from cmad_lfa.cli.common import run_output_dir, to_plain_dict
from cmad_lfa.datasets import DataModule
from cmad_lfa.evaluation import evaluate_model
from cmad_lfa.models import build_model
from cmad_lfa.training.engine import load_trained_model

CONFIG_PATH = str(Path(__file__).resolve().parents[3] / "configs")


@hydra.main(config_path=CONFIG_PATH, config_name="config", version_base=None)
def main(cfg: object) -> None:
    config = to_plain_dict(cfg)  # type: ignore[arg-type]
    output_dir = run_output_dir(config)
    datamodule = DataModule(config["data"], config["runtime"]).prepare()
    model = build_model(
        config["model"],
        feature_dim=datamodule.feature_dim,
        feature_groups=datamodule.feature_groups,
        window_size=int(config["data"]["window_size"]),
    )
    checkpoint_candidates = [
        output_dir / "best_model.pt",
        output_dir / "best_model.pkl",
    ]
    checkpoint = next((path for path in checkpoint_candidates if path.exists()), None)
    if checkpoint is None:
        raise FileNotFoundError(f"No checkpoint found under {output_dir}")
    model = load_trained_model(model, checkpoint)
    evaluate_model(
        model,
        datamodule,
        config["model"],
        config["eval"],
        config["runtime"],
        str(output_dir),
    )


if __name__ == "__main__":
    main()
