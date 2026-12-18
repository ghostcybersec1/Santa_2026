PYTHON ?= .venv/bin/python
export MLFLOW_DISABLE_TELEMETRY := true
export MLFLOW_DISABLE_AGENT_HINT := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export LOCAL_UID := $(shell id -u)
export LOCAL_GID := $(shell id -g)

.PHONY: setup notebook-filter train audit test verify freeze notebook api dashboard tracking up down docker-train
setup:
	python3.13 -m venv .venv
	$(PYTHON) -m pip install -r requirements/full.lock
	$(PYTHON) -m pip check
notebook-filter:
	git config --local filter.notebook-source.clean 'python3 tools/notebook_source.py'
	git config --local filter.notebook-source.required true
train:
	$(PYTHON) -m src.batch.run
audit:
	$(PYTHON) -c 'from src.feature_pipeline.dataset import prepare; from pathlib import Path; prepare(Path(".")); print(Path("reports/audit.json").read_text())'
test:
	$(PYTHON) -m pytest -q
verify:
	$(PYTHON) tools/verify_submission.py
freeze:
	$(PYTHON) tools/freeze_run.py
notebook:
	$(PYTHON) -m jupyter lab notebooks
api:
	$(PYTHON) -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
dashboard:
	$(PYTHON) -m streamlit run src/dashboard/app.py --server.address=127.0.0.1 --server.port=8501
tracking:
	.venv/bin/mlflow server --host 127.0.0.1 --port 5056 --workers 1 --backend-store-uri sqlite:///mlruns/santa.db --no-serve-artifacts
up:
	docker compose up --build --wait api dashboard
down:
	docker compose --profile tracking --profile batch down
docker-train:
	mkdir -p outputs reports mlruns artifacts data/processed
	docker compose --profile batch run --build --rm training
