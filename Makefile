# Reproducible entrypoints. Every experiment in the report should be runnable
# from a line in this file. `make help` lists what exists.

.DEFAULT_GOAL := help
PYTHON ?= python
EXP    ?= baseline_single_scan

.PHONY: help setup install lint format typecheck test check cohort preprocess train evaluate ablation tune final evaluate-final sweep-status report figures compare clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# --- environment -----------------------------------------------------------

setup:  ## Create a virtualenv and install the package with dev extras
	$(PYTHON) -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -e ".[dev,notebooks]"
	.venv/bin/pre-commit install

install:  ## Install the package in editable mode into the active environment
	$(PYTHON) -m pip install -e ".[dev]"

# --- quality gates ---------------------------------------------------------

lint:  ## Lint with ruff
	ruff check src tests

format:  ## Format with ruff
	ruff format src tests
	ruff check --fix src tests

typecheck:  ## Type-check with mypy
	mypy

test:  ## Run tests that need no cohort, no GPU, and are not slow
	pytest -m "not requires_data and not requires_gpu and not slow"

test-all:  ## Run every test including slow ones. 3D volumes at the production shape take minutes on CPU.
	pytest -m "not requires_data and not requires_gpu"

check: lint typecheck test  ## Run every gate CI runs

# --- pipeline --------------------------------------------------------------

cohort:  ## Build the subject-level cohort manifest and partitions
	$(PYTHON) -m oasis_dl.cli.build_cohort

preprocess:  ## Run the MRI preprocessing pipeline over the cohort
	$(PYTHON) -m oasis_dl.cli.preprocess

train:  ## Train one experiment:  make train EXP=proposed_b_anatomy
	$(PYTHON) -m oasis_dl.cli.train experiment=$(EXP)

evaluate:  ## Evaluate one experiment on the held-out test subjects
	$(PYTHON) -m oasis_dl.cli.evaluate experiment=$(EXP)

ablation:  ## Run the two core ablations across all five experiments
	$(PYTHON) -m oasis_dl.cli.train --multirun \
		experiment=baseline_single_scan,proposed_a_longitudinal,proposed_b_anatomy

# Tuning on validation, then seeds, then one test read per run (configs/sweep.yaml).
# Extra Hydra overrides go in SWEEP_ARGS and must be the same for all three steps:
#   make tune SWEEP_ARGS="--override training.num_workers=8"
SWEEP_ARGS ?=
RUNS ?= experiments/final

tune:  ## Tune every arm on validation (configs/sweep.yaml); re-run to resume
	$(PYTHON) -m oasis_dl.cli.sweep tune $(SWEEP_ARGS)

final:  ## Train each arm's chosen setting once per final seed; re-run to resume
	$(PYTHON) -m oasis_dl.cli.sweep final $(SWEEP_ARGS)

evaluate-final:  ## Read test once per final run. Only after tuning and final runs are done
	$(PYTHON) -m oasis_dl.cli.sweep evaluate --tuning-complete $(SWEEP_ARGS)

sweep-status:  ## Show which tuning and final runs are done
	$(PYTHON) -m oasis_dl.cli.sweep status

report:  ## Regenerate result tables from recorded runs (reads records, reruns nothing)
	$(PYTHON) -m oasis_dl.cli.report --runs $(RUNS)

figures:  ## Draw the results figures from recorded runs into results/figures
	$(PYTHON) -m oasis_dl.cli.figures --runs $(RUNS)

compare:  ## Paired test ROC-AUC differences between arms (needs test predictions)
	$(PYTHON) -m oasis_dl.cli.compare --runs $(RUNS) --out $(RUNS)/paired_differences

# --- housekeeping ----------------------------------------------------------

clean:  ## Remove caches and build artifacts (never touches data/ or results/)
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info outputs multirun
