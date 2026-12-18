# How the calculator runs

The notebook and the production job use the same program semantics, feature calculations, native compiler and independent verifier. The first notebook embeds the solver for offline use. The second executes the modules from the repository.

```mermaid
flowchart LR
    A[Official raw CSVs] --> B[Schema and integer checks]
    B --> C[22 input features]
    B --> D[200 practice puzzles × 12 policies]
    D --> E[Verified training costs]
    E --> F[Optuna and five-fold validation]
    C --> F
    F --> G[Freeze choice and check 40 puzzles]
    G --> H[Refit on all 200]
    H --> I[Two recommendations per puzzle]
    C --> I
    I --> J[Native search and 48-register scheduling]
    J --> K[Rebuild and share arithmetic branches]
    L[Original verified programs] --> M[Keep shorter programs and recombine]
    K --> M
    M --> N[Replay written CSV and archive]
    N --> O[Local MLflow]
    N --> P[Aggregate summary and fitted selector]
    P --> Q[FastAPI]
    Q --> R[Streamlit]
```

## The selection experiment

The classifier label is one when a policy finishes within a tuned tolerance of the row minimum. The cost models regress centered losses. The pair model estimates the cost of the better member of each of 66 possible pairs. Every model recommends two distinct policies. The fixed control greedily minimizes aggregate training cost and then adds a complementary policy. Neither the family label nor the puzzle ID enters a model.

For the initial deployment the selector is chosen by the total number of executable steps across validation puzzles. If tied, the first method in the declared comparison order wins, with the fixed pair first. Fit times are measured for a single pass over the five development folds, separately from tuning. Training is rerunnable using [Optuna's seeded TPE sampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html). The [MLflow tracking](https://mlflow.org/docs/latest/ml/tracking/) store records metrics, parameters and artifacts. This is a manually triggered, finite batch. No scheduler daemon is required.

## Operational boundaries

- `data/raw` is read-only input. `data/processed` and `reports` are local working files. The raw sample is scored only after program construction.
- `outputs/baseline` contains the standalone run. With no matching baseline, the batch recomputes the original strategy. The restart changes the search seed and uses the fitted selector.
- `outputs/cache` stores construction batches keyed by executable digest, puzzle and effort. Rewrites also include the exact parent programs and round count. A cache hit is replayed before reuse.
- `outputs/releases` preserves snapshots by total score and digest. `outputs/production` holds the promoted run. A higher-cost challenger stays in the archive and cannot replace a shorter live release. One writer should own an output directory.
- `artifacts/summary.json` is the aggregate API contract. The local model is loaded only if its SHA-256 matches the summary. The dashboard receives no raw competition rows. Requests are computed on demand and are not added to training data.
- All services are local. The HTTP solver validates a bounded request, tries two policies and returns a trace. The full batch also performs additional search, recombination and an independent CSV audit. The HTTP solver does not replace the batch.
