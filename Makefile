# ReconLoop developer commands. Run `make help` for the list.

PYTHON ?= python
SEED   ?= 42

.PHONY: help install run run-offline dashboard demo test coverage lint format typecheck check clean

help:  ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-12s %s\n", $$1, $$2}'

install:  ## Install ReconLoop with development tools (editable)
	$(PYTHON) -m pip install -e ".[dev]"

run:  ## Run the full pipeline on synthetic data (SEED=42)
	$(PYTHON) -m reconloop --seed $(SEED)

run-offline:  ## Run without calling Claude
	$(PYTHON) -m reconloop --seed $(SEED) --no-agent

dashboard:  ## Open the Streamlit dashboard on the latest output
	$(PYTHON) -m streamlit run src/reconloop/dashboard/app.py

demo:  ## Re-record the README demo (needs Node.js + Playwright and ffmpeg)
	./scripts/record_demo.sh

test:  ## Run the test suite
	$(PYTHON) -m pytest

coverage:  ## Run tests with a coverage report
	$(PYTHON) -m pytest --cov --cov-report=term-missing

lint:  ## Lint and check formatting
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

format:  ## Auto-format and fix lint issues
	$(PYTHON) -m ruff format src tests
	$(PYTHON) -m ruff check --fix src tests

typecheck:  ## Static type check (mypy --strict)
	$(PYTHON) -m mypy

check: lint typecheck test  ## Everything CI runs

clean:  ## Remove generated data, outputs and caches
	rm -rf data/generated output .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
