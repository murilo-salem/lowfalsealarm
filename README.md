# CMAD-LFA

Research codebase for low-false-alarm conformal multisensor anomaly detection on SMAP, MSL, SWaT, and WADI.

## What is included

- Unified dataset adapters for `SMAP`, `MSL`, `SWaT`, `WADI`, and a synthetic dummy dataset.
- Baselines: GRU forecasting, temporal autoencoder, VAE, residual Isolation Forest, and a lightweight transformer baseline.
- Main method: temporal backbone, predictive/reconstructive/cross-sensor heads, hybrid anomaly score, conformal calibration, and temporal persistence.
- Evaluation focused on low-false-alarm metrics, event-level metrics, calibration, and cross-domain experiments.
- Report generation for tables, figures, and a technical paper draft.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
make test
make train_dummy
```

## Dataset layout

Raw public files should be placed under `data/raw/<dataset_name>/`.

### SMAP / MSL

Preferred input is the common benchmark layout:

```text
data/raw/SMAP/SMAP_train.npy
data/raw/SMAP/SMAP_test.npy
data/raw/SMAP/SMAP_test_label.npy
data/raw/MSL/MSL_train.npy
data/raw/MSL/MSL_test.npy
data/raw/MSL/MSL_test_label.npy
```

### SWaT

Supported raw filenames:

- `SWaT_Dataset_Normal_v1.xlsx`
- `SWaT_Dataset_Attack_v0.xlsx`
- `Normal.csv`
- `Attack.csv`
- `normal.csv`
- `attack.csv`

### WADI

Supported raw filenames:

- `WADI_14days_new.csv`
- `WADI_attackdataLABLE.csv`
- `Normal.csv`
- `Attack.csv`

## Main commands

```bash
python scripts/prepare_data.py data=SMAP
python scripts/train.py data=SMAP model=cmad_lfa experiment.name=smap_main experiment.output_dir=runs/smap_main
python scripts/evaluate.py data=SMAP model=cmad_lfa experiment.name=smap_main experiment.output_dir=runs/smap_main
python scripts/report.py data=SMAP experiment.name=smap_main experiment.output_dir=runs/smap_main
python scripts/paper.py
```

To fetch the public benchmark files into the expected layout:

```bash
python scripts/download_data.py
```

## Reproducibility

- All runs save config, metrics, plots, and checkpoints to `runs/<experiment_name>/`.
- Calibration splits are explicit and versioned in run manifests.
- The synthetic dataset is included to keep CI and smoke tests fully reproducible without external downloads.
