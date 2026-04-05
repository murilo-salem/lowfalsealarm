from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = [
    {
        "name": "wadi_epic2_pred_only_tcn",
        "overrides": [
            "data=WADI",
            "model=cmad_lfa",
            "runtime.device=cuda",
            "runtime.num_workers=8",
            "train.mixed_precision=false",
            "train.batch_size=256",
            "model.backbone=tcn",
            "model.score_weights.pred=1.0",
            "model.score_weights.recon=0.0",
            "model.score_weights.cross=0.0",
            "model.loss_weights.pred=1.0",
            "model.loss_weights.recon=0.0",
            "model.loss_weights.cross=0.0",
        ],
    },
    {
        "name": "wadi_epic2_recon_only_tcn",
        "overrides": [
            "data=WADI",
            "model=cmad_lfa",
            "runtime.device=cuda",
            "runtime.num_workers=8",
            "train.mixed_precision=false",
            "train.batch_size=256",
            "model.backbone=tcn",
            "model.score_weights.pred=0.0",
            "model.score_weights.recon=1.0",
            "model.score_weights.cross=0.0",
            "model.loss_weights.pred=0.0",
            "model.loss_weights.recon=1.0",
            "model.loss_weights.cross=0.0",
        ],
    },
    {
        "name": "wadi_epic2_pred_recon_tcn",
        "overrides": [
            "data=WADI",
            "model=cmad_lfa",
            "runtime.device=cuda",
            "runtime.num_workers=8",
            "train.mixed_precision=false",
            "train.batch_size=256",
            "model.backbone=tcn",
            "model.score_weights.pred=1.0",
            "model.score_weights.recon=1.0",
            "model.score_weights.cross=0.0",
            "model.loss_weights.pred=1.0",
            "model.loss_weights.recon=1.0",
            "model.loss_weights.cross=0.0",
        ],
    },
    {
        "name": "wadi_epic2_pred_recon_gru",
        "overrides": [
            "data=WADI",
            "model=cmad_lfa",
            "runtime.device=cuda",
            "runtime.num_workers=8",
            "train.mixed_precision=false",
            "train.batch_size=256",
            "model.backbone=gru",
            "model.score_weights.pred=1.0",
            "model.score_weights.recon=1.0",
            "model.score_weights.cross=0.0",
            "model.loss_weights.pred=1.0",
            "model.loss_weights.recon=1.0",
            "model.loss_weights.cross=0.0",
        ],
    },
    {
        "name": "wadi_epic2_full_manual_subsystem",
        "overrides": [
            "data=WADI",
            "model=cmad_lfa",
            "runtime.device=cuda",
            "runtime.num_workers=8",
            "train.mixed_precision=false",
            "train.batch_size=256",
            "data.feature_group_strategy=manual_subsystem",
            "model.backbone=tcn",
        ],
    },
    {
        "name": "wadi_epic2_full_corr_robust",
        "overrides": [
            "data=WADI",
            "model=cmad_lfa",
            "runtime.device=cuda",
            "runtime.num_workers=8",
            "train.mixed_precision=false",
            "train.batch_size=256",
            "data.feature_group_strategy=correlation_robust",
            "model.backbone=tcn",
        ],
    },
    {
        "name": "wadi_epic2_full_hierarchical",
        "overrides": [
            "data=WADI",
            "model=cmad_lfa",
            "runtime.device=cuda",
            "runtime.num_workers=8",
            "train.mixed_precision=false",
            "train.batch_size=256",
            "data.feature_group_strategy=hierarchical",
            "model.backbone=tcn",
        ],
    },
]


def main() -> None:
    for spec in EXPERIMENTS:
        output_dir = ROOT / "runs" / spec["name"]
        if not is_complete(output_dir):
            _run(
                [
                    "scripts/train.py",
                    *spec["overrides"],
                    f"experiment.name={spec['name']}",
                    f"experiment.output_dir=runs/{spec['name']}",
                ]
            )
        _run(
            [
                "scripts/report.py",
                "data=WADI",
                f"experiment.name={spec['name']}",
                f"experiment.output_dir=runs/{spec['name']}",
            ]
        )
    _run(["scripts/analyze_wadi_epic2.py"])


def is_complete(run_dir: Path) -> bool:
    required = [
        "best_model.pt",
        "config.json",
        "evaluation.json",
        "history.json",
        "metrics.jsonl",
        "score_components.json",
        "summary.json",
    ]
    return all((run_dir / name).exists() for name in required)


def _run(args: list[str]) -> None:
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
