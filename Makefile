PYTHON ?= python3
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python
MODELS ?= qwen2.5-coder:7b
PORT_API ?= 8000
PORT_UI ?= 8501

.PHONY: help setup install download run-api run-ui test lint format eval docker-up docker-down clean

help:
	@echo "make setup       Create venv, install deps, download Chinook"
	@echo "make run-api     Start FastAPI on :$(PORT_API)"
	@echo "make run-ui      Start Streamlit on :$(PORT_UI)"
	@echo "make test        Run pytest"
	@echo "make eval        Run evaluation (MODELS='a b')"
	@echo "make docker-up   Build and start the full stack"

setup: $(VENV)/bin/activate
	$(PIP) install -r requirements-dev.txt
	$(PY) data/download_chinook.py

$(VENV)/bin/activate:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip

install: $(VENV)/bin/activate
	$(PIP) install -r requirements-dev.txt

download: $(VENV)/bin/activate
	$(PY) data/download_chinook.py

run-api: $(VENV)/bin/activate
	$(VENV)/bin/uvicorn api.main:app --host 0.0.0.0 --port $(PORT_API) --reload

run-ui: $(VENV)/bin/activate
	$(VENV)/bin/streamlit run ui/streamlit_app.py --server.port $(PORT_UI)

test: $(VENV)/bin/activate
	$(VENV)/bin/pytest

lint: $(VENV)/bin/activate
	$(VENV)/bin/ruff check .

format: $(VENV)/bin/activate
	$(VENV)/bin/black .
	$(VENV)/bin/ruff check --fix .

eval: $(VENV)/bin/activate
	$(PY) eval/run_eval.py --models $(MODELS)

docker-up:
	docker compose up --build

docker-down:
	docker compose down

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
