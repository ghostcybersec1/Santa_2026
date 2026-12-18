# Local deployment

Use Docker Compose v2 and a Linux x86-64 host. The tested images use Python 3.13, GNU C++17, OpenMP and CPU builds of XGBoost and LightGBM. The main services listen only on loopback.

| Service | Address | Source of truth |
|---|---|---|
| FastAPI | [API documentation](http://127.0.0.1:8000/docs) | Read-only model and summary mounted from `artifacts/` |
| Streamlit | [Dashboard](http://127.0.0.1:8501) | HTTP calls to FastAPI inside the Compose network |
| MLflow | [Experiment tracking](http://127.0.0.1:5056) | Local SQLite database and files under `mlruns/` |

From the repository root, `make up` starts FastAPI and Streamlit. `docker compose --profile tracking up --build -d tracking` adds the tracking UI. `make down` stops this project. The tracking container mounts the same `mlruns/` directory at the host's absolute project path as well as `/app/mlruns` so file URIs recorded by either execution environment resolve. It does not mount the rest of the host project at the absolute path.

## Training

Run `make docker-train` for an isolated CPU batch with the raw directory mounted read-only. The Makefile passes the current Linux UID and GID for output ownership. Writable mounts cover derived data, reports, artifacts, MLflow and outputs. Run a single batch writer at a time. After promotion, use `docker compose restart api` to load the new model. Run `python3 tools/smoke.py` to check the API, replay a synthetic answer and verify dashboard health.

The first Docker build downloads dependencies. The dashboard, API and batch require no external data service after installation. The service image includes aggregate results when available. It contains no competition CSVs or trained model weights. A fresh checkout can run the fixed-pair demo. A successful batch enables learned inference.

## Operations

- The optional `.env.example` lists host port overrides. Keep default loopback bindings unless you separately configure authentication and transport security.
- The live solver accepts 1–8 distinct starts and 1–32 distinct targets. It allows two concurrent requests per API worker. It uses exact BFS through limit 16 and an effort-limited search otherwise. It cannot launch batch jobs or load arbitrary models.
- Model files use joblib. Load only your own trusted artifacts. The digest check detects a mismatched pair of files. It does not authenticate files supplied by a third party.
- Inspect logs with `docker compose logs --tail=100 api dashboard`. A missing summary enables the fixed demo. A checksum mismatch stops model startup. Restore the matching model and summary together or rerun the batch.
- Release files, the model and the database live on the host. Rebuilding the image leaves them in place. No cloud infrastructure, GitHub publishing or Kaggle upload is configured.
