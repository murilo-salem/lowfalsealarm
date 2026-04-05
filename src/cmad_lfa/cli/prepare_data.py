from __future__ import annotations

import hydra
import numpy as np

from cmad_lfa.cli.common import to_plain_dict
from cmad_lfa.datasets import DataModule
from cmad_lfa.utils.io import ensure_dir, save_json, save_npz

CONFIG_PATH = str(__import__("pathlib").Path(__file__).resolve().parents[3] / "configs")


@hydra.main(config_path=CONFIG_PATH, config_name="config", version_base=None)
def main(cfg: object) -> None:
    config = to_plain_dict(cfg)  # type: ignore[arg-type]
    datamodule = DataModule(config["data"], config["runtime"]).prepare()
    if datamodule.dataset_bundle is None:
        raise RuntimeError("Dataset preparation failed.")
    target_dir = ensure_dir(config["data"]["processed_dir"])
    metadata = {
        "dataset_name": datamodule.dataset_bundle.dataset_name,
        "feature_names": datamodule.dataset_bundle.feature_names,
        "feature_groups": datamodule.dataset_bundle.feature_groups,
        "metadata": datamodule.dataset_bundle.metadata,
    }
    save_json(target_dir / "metadata.json", metadata)
    for split_name, split in datamodule.dataset_bundle.splits.items():
        payload = {"X": split.X, "y": split.y}
        if split.timestamps is not None:
            payload["timestamps"] = np.asarray(split.timestamps)
        save_npz(target_dir / f"{split_name}.npz", **payload)


if __name__ == "__main__":
    main()
