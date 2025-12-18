# SafeMotion Edge — Makefile
# Usage: make <target>

VENV := ../IMU
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: install install-dev train eval benchmark serve dashboard test lint clean

install:
	$(PIP) install -r requirements.txt

install-dev:
	$(PIP) install -r requirements-dev.txt

# ── Data & Training ────────────────────────────────────────────────────────
train:
	$(PYTHON) scripts/train_all.py --model all

train-quick:
	$(PYTHON) scripts/train_all.py --model tcn --quick

train-rf:
	$(PYTHON) scripts/train_all.py --model rf

train-tcn:
	$(PYTHON) scripts/train_all.py --model tcn

# ── Evaluation ─────────────────────────────────────────────────────────────
eval:
	$(PYTHON) scripts/evaluate.py

# ── Benchmarking ────────────────────────────────────────────────────────────
benchmark:
	$(PYTHON) scripts/benchmark.py

# ── Serve API ──────────────────────────────────────────────────────────────
serve:
	$(VENV)/bin/uvicorn safemotion.api.app:app --host 0.0.0.0 --port 8000 --reload

# ── Dashboard ─────────────────────────────────────────────────────────────
dashboard:
	$(VENV)/bin/streamlit run dashboard/app.py

# ── Tests ──────────────────────────────────────────────────────────────────
test:
	$(VENV)/bin/pytest tests/ -v --tb=short

test-cov:
	$(VENV)/bin/pytest tests/ -v --cov=safemotion --cov-report=term-missing

# ── Lint ───────────────────────────────────────────────────────────────────
lint:
	$(VENV)/bin/ruff check safemotion/ scripts/ tests/

lint-fix:
	$(VENV)/bin/ruff check --fix safemotion/ scripts/ tests/

# ── Clean ──────────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ | xargs rm -rf
	find . -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache
	rm -rf data/processed artifacts logs
