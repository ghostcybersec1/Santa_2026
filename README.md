# Santa 2026 · The Elf Calculator

[Competition](https://www.kaggle.com/competitions/santa-2026) · [Standalone notebook](notebooks/01_elf_calculator.ipynb) · [Production notebook](notebooks/02_model_selection.ipynb) · [Evaluation checklist](docs/evaluation.md) · [Research](docs/research.md) · [Architecture](docs/architecture.md)

**Kaggle scored 163,847 instructions across 1,000 puzzles.** Kaggle accepted [submission 60076861](https://www.kaggle.com/competitions/santa-2026/submissions) on 18 December 2026. The submitted release removes 2,032 instructions from the previous candidate. It improves 503 puzzles and makes none longer. Its median length is 162 and its longest program uses 348 of the 4,096 allowed instructions.

The project learns which arithmetic searches to run, generates executable programs and verifies every operation against the [calculator rules](https://www.kaggle.com/competitions/santa-2026/data). The [official score](https://www.kaggle.com/competitions/santa-2026/overview/evaluation) is the total number of instructions, with lower totals ranking higher. The official result matched the independent replay exactly. Running the batch locally never uploads a submission.

![Santa 2026 dashboard showing the verified score, search progress and program-length distribution](docs/assets/dashboard.png)

## Start here

The [aggregate results](artifacts/summary.json), notebook source and dashboard screenshots are available without the competition files. The entire `data/` directory, notebook outputs, model weights, experiment database, per-puzzle records and submission files stay local. Running the production pipeline generates `submission.csv`, `metrics.json` and `per_puzzle.csv` under `outputs/production/`.

| I want to… | Open or run |
|---|---|
| See the score and try a puzzle | [Streamlit](http://127.0.0.1:8501) |
| Send a request or inspect validation | [FastAPI documentation](http://127.0.0.1:8000/docs) |
| Inspect development and holdout results | [MLflow](http://127.0.0.1:5056) or the Model trials tab |
| Rebuild the best search from official files | [Notebook 02](notebooks/02_model_selection.ipynb) or `make train` |
| Run with only an attached Kaggle dataset | [Notebook 01](notebooks/01_elf_calculator.ipynb), the earlier 165,879-step standalone solver |
| Check the written program file | `make verify` |

## Reproduce locally

Use Python 3.13, GNU g++ with C++17 and OpenMP, and a Linux CPU. The tested local environment used Python 3.13.5 and g++ 14.2. For Docker, see the [deployment guide](infra/README.md). No GPU, hosted experiment tracker or external training dataset is required.

1. Put the three extracted [official CSVs](https://www.kaggle.com/competitions/santa-2026/data) in a local `data/raw/` directory as described in the [data contract](docs/data.md).
2. From the project root, set up the pinned environment and run the pipeline.

```bash
make setup
make notebook-filter
make audit
make train
make verify
make test
```

3. Start the local services and run the synthetic smoke check.

```bash
make up
docker compose --profile tracking up --build -d tracking
python3 tools/smoke.py
```

Run `make notebook-filter` once per clone to remove execution outputs from staged notebooks while preserving local results. Use `make notebook` for JupyterLab. If a kernel is already open, select the project’s Python environment and restart it before running all cells. To use containers for the batch itself, run `make docker-train`. The API loads a verified model at startup. Restart it with `docker compose restart api` after a new release. Stop this project’s services with `make down`.

## What the ML model contributes

We generated 2,400 policy outcomes from 200 practice puzzles. A training record contains 22 numeric puzzle features and the costs of 12 search strategies. Three attempts could not be scheduled. The training penalty for those entries is eight steps above the worst executable strategy on that row. At evaluation, only executable programs can win.

We stratified by practice family and kept all outcomes from each puzzle together. Optuna evaluated 12 configurations for each of six model variants over five folds of 160 development puzzles. The 40 remaining practice puzzles were evaluated after freezing the choice. The practice set also informed solver development, so this diagnostic applies to the current search family.

| Model | Development steps · 160 puzzles | Reserved steps · 40 puzzles |
|---|---:|---:|
| Fixed pair | 31,533 | 7,516 |
| **Extra Trees cost model** | **31,417** | **7,496** |
| Pairwise Extra Trees | 31,421 | 7,518 |
| LightGBM cost model | 31,436 | 7,500 |
| XGBoost classifier | 31,441 | 7,509 |
| XGBoost cost model | 31,446 | 7,504 |
| LightGBM classifier | 31,456 | 7,507 |

The selected Extra Trees model uses 320 trees, a minimum leaf size of one, and a feature fraction of 0.7. It predicts relative cost. The classifiers predict whether a policy comes within a tuned tolerance of the best length. The pairwise model considers all 66 pairs. We selected on actual executable instruction count. Classification accuracy would give the same penalty to a one-step miss and a hundred-step miss.

On the 1,000 scored puzzles, the learned pair saved **410 instructions** relative to a fixed pair using the same new seed and the same number of policy calls. It won 263 rows, tied 607 and lost 130. Sixteen tiny puzzles use exact search on both sides. Individual policies can take different amounts of CPU time.

## How the final score was obtained

| Stage | Total instructions | Interpretation |
|---|---:|---|
| Official sample | 1,490,379 | Read only after constructing the candidate |
| Binary fallback and exact tiny search | 1,463,413 | Independent executable baseline |
| Fixed pair | 191,102 | Two policies per non-tiny puzzle |
| Learned pair | 190,692 | Same policy count |
| Best of both pairs | 190,143 | More calls where the pairs differ |
| Wider search and branch replacement | 170,564 | Compare actual dependency costs |
| Removing and sharing helpers | 166,326 | Three graph-repair rounds |
| Fresh search after recombination | 166,046 | Second seed on its own |
| Previous verified release | 165,879 | Original solver and seed |
| Shorter of the two programs per puzzle | 163,978 | 1,901 saved from the previous release |
| **Final branch recombination** | **163,847** | **Another 131 saved** |

The fresh search by itself was 167 instructions longer than the previous release. Its strength was finding different short programs. Keeping the best solution per puzzle and borrowing useful intermediate values improved the final result. The full gain includes additional search compute. It cannot be credited entirely to tuning.

The verified CSV is 89.01% shorter than the supplied sample by instruction count. The independent interpreter calculated SHA-256 `b5c4bb3add34d2c212582c4c476f2cdd0c2ccb054e1ac6adcaf454ec3728bd70`. A private snapshot of the submitted CSV is preserved at `outputs/releases/163847-b5c4bb3add34/submission.csv` on the originating machine.

[View the interactive puzzle lab](docs/assets/puzzle-lab.png) · [View the model comparison](docs/assets/model-trials.png)

## Project layout

```text
Santa_2026/
├── notebooks/              01 standalone solver · 02 production experiment
├── data/                   raw inputs · processed matrices
├── src/
│   ├── feature_pipeline/   schema checks, profiling, training labels
│   ├── training_pipeline/  six model variants, Optuna, MLflow
│   ├── solver/             C++ construction, scheduling, rewrites and Python replay
│   ├── batch/              orchestration, comparisons and verified release
│   ├── inference_pipeline/ trusted model loading and single-puzzle search
│   ├── api/                FastAPI request and response contracts
│   └── dashboard/          Streamlit interface and local vector artwork
├── artifacts/              aggregate results and private fitted selector
├── outputs/                baseline, cache, production and frozen releases
├── reports/                audit, trial table and practice predictions
├── mlruns/                 local MLflow SQLite database and artifacts
├── tests/                  arithmetic, models, isolation, HTTP and release checks
├── tools/                  notebook assembly, independent verifier and smoke tests
├── examples/               synthetic API input
├── docs/                   research, evaluation checklist and system design
├── infra/                  deployment and operating procedures
├── requirements/           pinned model, service and full environments
└── .github/workflows/      local CI definition for future use
```

The deployment image excludes raw data, private submissions and fitted weights. The API reads a local model through a read-only mount. With no trusted model it identifies its fixed-pair fallback. The full training run records a parent experiment and seven comparison runs in MLflow. It archives the 72 trial records, model, inputs’ digests and score breakdown.

## Try the API

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/summary
curl -fsS -H 'Content-Type: application/json' --data @examples/puzzle.json \
  http://127.0.0.1:8000/v1/solve
```

`POST /v1/verify` accepts the same fields plus a `program` array. The [smoke test](tools/smoke.py) shows the round trip. The dashboard offers an interactive trace, first-hit markers and JSON download. The calculator uses a smaller budget than the batch. It makes no global optimality claim above the exact tiny cutoff.

## Next experiment

The 330 puzzles with a largest target over 50 bits still consume 69,963 instructions. Compare jointly rebuilding two connected branches against independent seeds on the same rows, at equal CPU time. Measure the savings that survive register allocation and independent replay. Retain previous solutions whenever a proposed change fails.
