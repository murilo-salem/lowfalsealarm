from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub
import requests

from cmad_lfa.cli.common import project_root
from cmad_lfa.utils.io import ensure_dir

NASA_URLS = {
    "SMAP": {
        "SMAP_train.npy": "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/SMAP/SMAP_train.npy?download=true",
        "SMAP_test.npy": "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/SMAP/SMAP_test.npy?download=true",
        "SMAP_test_label.npy": "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/SMAP/SMAP_test_label.npy?download=true",
    },
    "MSL": {
        "MSL_train.npy": "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/MSL/MSL_train.npy?download=true",
        "MSL_test.npy": "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/MSL/MSL_test.npy?download=true",
        "MSL_test_label.npy": "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/MSL/MSL_test_label.npy?download=true",
    },
}

KAGGLE_DATASETS = {
    "SWaT": {
        "slug": "vishala28/swat-dataset-secure-water-treatment-system",
        "files": {
            "normal.csv": "Normal.csv",
            "attack.csv": "Attack.csv",
            "merged.csv": "merged.csv",
        },
    },
    "WADI": {
        "slug": "giovannimonco/wadi-data",
        "files": {
            "WADI_14days_new.csv": "WADI_14days_new.csv",
            "WADI_attackdataLABLE.csv": "WADI_attackdataLABLE.csv",
        },
    },
}


def main() -> None:
    root = project_root()
    raw_root = ensure_dir(root / "data" / "raw")
    for dataset_name, files in NASA_URLS.items():
        dataset_dir = ensure_dir(raw_root / dataset_name)
        for filename, url in files.items():
            _download_file(url, dataset_dir / filename)

    for dataset_name, spec in KAGGLE_DATASETS.items():
        cache_dir = Path(kagglehub.dataset_download(spec["slug"]))
        target_dir = ensure_dir(raw_root / dataset_name)
        for source_name, target_name in spec["files"].items():
            source = cache_dir / source_name
            if not source.exists():
                raise FileNotFoundError(f"Expected {source_name} in {cache_dir}")
            target = target_dir / target_name
            if not target.exists() or source.stat().st_size != target.stat().st_size:
                shutil.copy2(source, target)


def _download_file(url: str, target_path: Path) -> None:
    if target_path.exists() and target_path.stat().st_size > 0:
        return
    ensure_dir(target_path.parent)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with target_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)


if __name__ == "__main__":
    main()
