PYTHON ?= python3.11
PY ?= .venv/bin/python

.PHONY: install test lint run report clean

install:
	$(PYTHON) -m venv .venv
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install -e . --no-deps

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

run:
	$(PY) -m cervical_risk all

report:
	$(PY) -m cervical_risk report

clean:
	rm -rf artifacts .pytest_cache .ruff_cache
