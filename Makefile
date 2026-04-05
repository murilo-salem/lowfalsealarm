PYTHON ?= $(shell if [ -x .venv-sys/bin/python ]; then echo .venv-sys/bin/python; elif [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: install format lint typecheck test download_data train_dummy prepare_dummy report_dummy paper_dummy

install:
	$(PYTHON) -m pip install -e .[dev]

format:
	$(PYTHON) -m black src tests scripts
	$(PYTHON) -m ruff check --fix src tests scripts

lint:
	$(PYTHON) -m black --check src tests scripts
	$(PYTHON) -m ruff check src tests scripts

typecheck:
	$(PYTHON) -m mypy src

test:
	$(PYTHON) -m pytest

download_data:
	$(PYTHON) scripts/download_data.py

train_dummy:
	$(PYTHON) scripts/train.py data=synthetic experiment.name=dummy experiment.output_dir=runs/dummy

prepare_dummy:
	$(PYTHON) scripts/prepare_data.py data=synthetic

report_dummy:
	$(PYTHON) scripts/report.py data=synthetic experiment.name=dummy experiment.output_dir=runs/dummy

paper_dummy:
	$(PYTHON) scripts/paper.py
