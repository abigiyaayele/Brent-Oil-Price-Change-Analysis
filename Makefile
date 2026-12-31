PYTHON ?= python3
BIN := .venv/bin

.PHONY: setup pipeline refresh test test-fast lint format dashboard lock

setup:
	$(PYTHON) -m venv .venv
	$(BIN)/pip install --quiet --upgrade pip
	$(BIN)/pip install --quiet -r requirements.lock
	$(BIN)/pip install --quiet --no-deps -e .

pipeline:
	$(BIN)/brent run

# Downloads new prices. Run `make pipeline` afterwards to update the results.
refresh:
	$(BIN)/brent refresh

test:
	$(BIN)/pytest --cov=brent --cov-report=term

test-fast:
	$(BIN)/pytest -m "not slow"

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .
	$(BIN)/mypy

format:
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

dashboard:
	$(BIN)/streamlit run app/dashboard.py

lock:
	uv pip compile pyproject.toml --universal --python-version 3.12 --all-extras -o requirements.lock
