PYTHON ?= python

.PHONY: format lint type test quality development uplift meridian verify

format:
	$(PYTHON) -m ruff format src tests scripts

lint:
	$(PYTHON) -m ruff check src tests scripts

type:
	$(PYTHON) -m mypy src

test:
	$(PYTHON) -m pytest -q

quality: lint type test

development:
	$(PYTHON) scripts/run_sequential_development.py

uplift:
	$(PYTHON) scripts/run_uplift_development.py

meridian:
	MERIDIAN_BACKEND=jax XLA_PYTHON_CLIENT_PREALLOCATE=false $(PYTHON) scripts/run_meridian_fit.py --output artifacts/development/E10.json

verify:
	$(PYTHON) scripts/final_verify.py
