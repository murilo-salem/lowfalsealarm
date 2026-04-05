from __future__ import annotations

from pathlib import Path

import hydra

from cmad_lfa.cli.common import run_output_dir, to_plain_dict
from cmad_lfa.datasets import DataModule
from cmad_lfa.evaluation import evaluate_model
from cmad_lfa.models import build_model
from cmad_lfa.training.engine import Trainer, load_trained_model
from cmad_lfa.utils.io import save_json
from cmad_lfa.utils.random import seed_everything

CONFIG_PATH = str(Path(__file__).resolve().parents[3] / "configs")


@hydra.main(config_path=CONFIG_PATH, config_name="config", version_base=None)
def main(cfg: object) -> None:
    config = to_plain_dict(cfg)  # type: ignore[arg-type]
    seed_everything(int(config["runtime"]["seed"]))
    output_dir = run_output_dir(config)
    datamodule = DataModule(config["data"], config["runtime"]).prepare()
    model = build_model(
        config["model"],
        feature_dim=datamodule.feature_dim,
        feature_groups=datamodule.feature_groups,
        window_size=int(config["data"]["window_size"]),
    )
    trainer = Trainer(config["train"], config["runtime"], output_dir, config)
    artifacts = trainer.fit(model, datamodule)
    if artifacts.best_checkpoint is not None:
        model = load_trained_model(model, artifacts.best_checkpoint)
    evaluation = evaluate_model(
        model,
        datamodule,
        config["model"],
        config["eval"],
        config["runtime"],
        str(output_dir),
    )
    save_json(
        Path(output_dir) / "summary.json",
        {
            "checkpoint": (
                str(artifacts.best_checkpoint) if artifacts.best_checkpoint is not None else None
            ),
            "metrics": evaluation.metrics,
            "smoothing": evaluation.smoothing,
        },
    )


if __name__ == "__main__":
    main()
