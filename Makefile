PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
export PYTHONPATH := src

.PHONY: install pipeline test lint api dashboard download-paysim

install:
	python3 -m venv .venv
	$(PIP) install -U pip
	$(PIP) install -r requirements-dev.txt

pipeline:
	$(PYTHON) -m appfraud.pipeline

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests scripts

api:
	$(PYTHON) -m uvicorn appfraud.api.main:app --host 0.0.0.0 --port 8000

dashboard:
	$(PYTHON) -m streamlit run src/appfraud/dashboard/app.py --server.address 0.0.0.0 --server.port 8501

download-paysim:
	$(PYTHON) scripts/download_paysim.py
