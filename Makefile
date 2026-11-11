VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
UVICORN := $(VENV)/bin/uvicorn

.PHONY: install run dev shell migrate migration test

install:
	python3 -m venv $(VENV)
	$(PIP) install -q -r requirements.txt

run:
	$(UVICORN) app.main:app --host 0.0.0.0 --port 8002

dev:
	$(UVICORN) app.main:app --host 0.0.0.0 --port 8002 --reload --reload-dir app

shell:
	$(PYTHON)

migrate:
	$(VENV)/bin/alembic upgrade head

migration:
	$(VENV)/bin/alembic revision --autogenerate -m "$(name)"

# Needs a Postgres on :55433 — see tests/conftest.py.
test:
	$(PIP) install -q -r requirements-dev.txt
	$(PYTHON) -m pytest -q
