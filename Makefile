PYTHON ?= python3.11
PY ?= .venv/bin/python

.PHONY: install test lint run report external clean

install:
	$(PYTHON) -m venv .venv
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install -e . --no-deps

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests scripts

run:
	$(PY) -m cervical_risk all

report:
	$(PY) -m cervical_risk report

external:
	$(PY) scripts/make_breast_cancer_csv.py
	$(PY) -m cervical_risk all --config configs/breast_cancer.yaml \
		--data-path artifacts/breast_cancer/breast_cancer.csv --docs reports/external/RESULTS.md

clean:
	rm -rf artifacts .pytest_cache .ruff_cache
