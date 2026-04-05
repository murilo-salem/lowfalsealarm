from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


EXPERIMENTS = [
    {
        "dataset": "SMAP",
        "name": "smap_full",
        "batch_size": 1024,
        "num_workers": 8,
        "mixed_precision": True,
    },
    {
        "dataset": "MSL",
        "name": "msl_full",
        "batch_size": 1024,
        "num_workers": 8,
        "mixed_precision": True,
    },
    {
        "dataset": "SWaT",
        "name": "swat_full",
        "batch_size": 512,
        "num_workers": 8,
        "mixed_precision": True,
    },
    {
        "dataset": "WADI",
        "name": "wadi_full",
        "batch_size": 256,
        "num_workers": 8,
        "mixed_precision": False,
    },
]


def main() -> None:
    for spec in EXPERIMENTS:
        output_dir = f"runs/{spec['name']}"
        if not _is_run_complete(ROOT / output_dir):
            _run(
                [
                    "scripts/train.py",
                    f"data={spec['dataset']}",
                    "model=cmad_lfa",
                    "runtime.device=cuda",
                    f"train.mixed_precision={str(spec['mixed_precision']).lower()}",
                    f"runtime.num_workers={spec['num_workers']}",
                    f"train.batch_size={spec['batch_size']}",
                    f"experiment.name={spec['name']}",
                    f"experiment.output_dir={output_dir}",
                ]
            )
        _run(
            [
                "scripts/report.py",
                f"data={spec['dataset']}",
                f"experiment.name={spec['name']}",
                f"experiment.output_dir={output_dir}",
            ]
        )
    _run(["scripts/paper.py"])


def _run(args: list[str]) -> None:
    command = [sys.executable, *args]
    subprocess.run(command, cwd=ROOT, check=True)


def _is_run_complete(run_dir: Path) -> bool:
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
