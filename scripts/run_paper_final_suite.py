from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
SEEDS = [42, 1337, 2025]

DATASET_SPECS = {
    "SMAP": {"batch_size": 1024, "mixed_precision": True, "num_workers": 8},
    "MSL": {"batch_size": 1024, "mixed_precision": True, "num_workers": 8},
    "SWaT": {"batch_size": 512, "mixed_precision": True, "num_workers": 8},
    "WADI": {"batch_size": 256, "mixed_precision": False, "num_workers": 8},
}

MAIN_MODELS = [
    {"alias": "gru_forecaster", "hydra": "gru_forecaster", "reuse_seed42": False, "extra": []},
    {
        "alias": "temporal_autoencoder",
        "hydra": "temporal_autoencoder",
        "reuse_seed42": False,
        "extra": [],
    },
    {"alias": "cmad_full", "hydra": "cmad_lfa", "reuse_seed42": True, "extra": []},
]

EXISTING_FULL_RUNS = {
    "SMAP": "smap_full",
    "MSL": "msl_full",
    "SWaT": "swat_full",
    "WADI": "wadi_full",
}


def main() -> None:
    for dataset, spec in DATASET_SPECS.items():
        for model in MAIN_MODELS:
            for seed in SEEDS:
                if model["reuse_seed42"] and seed == 42:
                    continue
                run_name = f"paper_main_{dataset.lower()}_{model['alias']}_seed{seed}"
                run_dir = RUNS_DIR / run_name
                if is_complete(run_dir):
                    continue
                run(
                    [
                        "scripts/train.py",
                        f"data={dataset}",
                        f"model={model['hydra']}",
                        "runtime.device=cuda",
                        f"runtime.seed={seed}",
                        f"runtime.num_workers={spec['num_workers']}",
                        f"train.batch_size={spec['batch_size']}",
                        f"train.mixed_precision={str(spec['mixed_precision']).lower()}",
                        f"experiment.name={run_name}",
                        f"experiment.output_dir=runs/{run_name}",
                        *model["extra"],
                    ]
                )

    cross_runs = [
        ("SMAP", "paper_cross_smap_pred_recon_tcn_seed42"),
        ("MSL", "paper_cross_msl_pred_recon_tcn_seed42"),
        ("SWaT", "paper_cross_swat_pred_recon_tcn_seed42"),
    ]
    pred_recon_overrides = [
        "model=cmad_lfa",
        "model.score_weights.pred=1.0",
        "model.score_weights.recon=1.0",
        "model.score_weights.cross=0.0",
        "model.loss_weights.pred=1.0",
        "model.loss_weights.recon=1.0",
        "model.loss_weights.cross=0.0",
    ]
    for dataset, run_name in cross_runs:
        spec = DATASET_SPECS[dataset]
        run_dir = RUNS_DIR / run_name
        if is_complete(run_dir):
            continue
        run(
            [
                "scripts/train.py",
                f"data={dataset}",
                "runtime.device=cuda",
                "runtime.seed=42",
                f"runtime.num_workers={spec['num_workers']}",
                f"train.batch_size={spec['batch_size']}",
                f"train.mixed_precision={str(spec['mixed_precision']).lower()}",
                f"experiment.name={run_name}",
                f"experiment.output_dir=runs/{run_name}",
                *pred_recon_overrides,
            ]
        )

    for family, base_overrides in [
        (
            "pred_recon_gru",
            [
                "model=cmad_lfa",
                "model.backbone=gru",
                "model.score_weights.pred=1.0",
                "model.score_weights.recon=1.0",
                "model.score_weights.cross=0.0",
                "model.loss_weights.pred=1.0",
                "model.loss_weights.recon=1.0",
                "model.loss_weights.cross=0.0",
            ],
        ),
        (
            "full_manual_subsystem",
            [
                "model=cmad_lfa",
                "data.feature_group_strategy=manual_subsystem",
            ],
        ),
    ]:
        for horizon in [1, 3, 5]:
            for window in [64, 128, 256]:
                if horizon == 1 and window == 128:
                    continue
                run_name = f"paper_wadi_{family}_h{horizon}_w{window}"
                run_dir = RUNS_DIR / run_name
                if is_complete(run_dir):
                    continue
                batch_size = 256 if window <= 128 else 128
                run(
                    [
                        "scripts/train.py",
                        "data=WADI",
                        "runtime.device=cuda",
                        "runtime.seed=42",
                        "runtime.num_workers=8",
                        "train.mixed_precision=false",
                        f"train.batch_size={batch_size}",
                        "train.epochs=6",
                        "train.early_stopping_patience=2",
                        f"data.window_size={window}",
                        f"data.horizon={horizon}",
                        f"model.predictive_horizon={horizon}",
                        "eval.label_reduction=any",
                        f"experiment.name={run_name}",
                        f"experiment.output_dir=runs/{run_name}",
                        *base_overrides,
                    ]
                )

    run(["scripts/analyze_paper_final_suite.py"])


def run(args: list[str]) -> None:
    command = [sys.executable, *args]
    subprocess.run(command, cwd=ROOT, check=True)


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


if __name__ == "__main__":
    main()
