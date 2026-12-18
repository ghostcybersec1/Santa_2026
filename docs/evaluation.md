# Evaluation and release checklist

Kaggle evaluates the submitted CSV by replaying all arithmetic. The sum of program lengths determines the ranking. One invalid instruction or missing target rejects the file. The [official evaluation](https://www.kaggle.com/competitions/santa-2026/overview/evaluation), [data contract](https://www.kaggle.com/competitions/santa-2026/data) and [rules](https://www.kaggle.com/competitions/santa-2026/rules) take precedence over this checklist.

## Competition requirements

| Requirement | How we check it | Evidence |
|---|---|---|
| UTF-8 CSV, exact `id,program` header, one row for every scored ID | Parse the serialized file and reject missing, duplicate or unknown rows | [Independent verifier](../tools/verify_submission.py) |
| Up to 4,096 instructions, up to 131,072 UTF-8 bytes per decoded program field | Check array length and the encoded field before replay | [Boundary tests](../tests/test_elf.py) |
| 48 registers, defined operands, legal arithmetic, exact division and positive values at or below the row cap | Load starting values at their ordered indices. Read both operands before writing. Replay using arbitrary-precision Python integers | [Solver and primary interpreter](../src/solver/engine.py) and separate standard-library implementation |
| Every target appears at least once | Give permanent credit for a starting value or any later write. Execute the entire suffix even after coverage | [Mutation and overwrite tests](../tests/test_elf.py) |
| Minimize the sum across the full scored set | Take the shorter valid candidate for each puzzle. Recompile, replay and retain only strict improvements from branch replacement | [Search and recombination](../src/batch/search.py) |
| Reproducibility and rights | Record input and program hashes, compiler or binary provenance, seeds, dependency versions and the selected model. Use only official data and self-generated programs | [Release code](../src/batch/release.py) and [source guide](../docs/research.md) |
| Official acceptance | Check the returned score against the frozen CSV | [Submission 60076861](https://www.kaggle.com/competitions/santa-2026/submissions) completed on 18 December 2026 with **163,847**, matching replay. |
| Final placement and prizes | Kaggle determines these at competition close | Still open. No manual final selection was made. |

## ML engineering checks

These are project quality checks. They do not add points to the Kaggle score.

| Area | Evidence and decision |
|---|---|
| Problem formulation | Predict which two arithmetic policies will minimize cost. One label vector records the lengths of 12 attempted programs for a puzzle. |
| Data quality and EDA | The [audit](../src/feature_pipeline/dataset.py) checks schema, ID set, legality, target ordering, feature shape and missingness. Both [notebooks](../notebooks/) describe the practice and scored populations. |
| Validation | Stratify practice by family. Assign 160 puzzles to development and 40 to a reserved diagnostic. Use five development folds. Expand a puzzle into policy examples only after splitting. The scored set is deterministic and has no hidden split. |
| Baselines and tuning | Compare fixed, Extra Trees, joint-pair Extra Trees, XGBoost and LightGBM cost models and classifiers. Run 12 seeded Optuna trials per trainable variant. Select the lowest realized validation total with a deterministic tie order. |
| Failure handling | Never count an invalid recommendation as a cheap success. Failed schedules receive a finite training penalty. A verified binary solution or the other policy provides the evaluation fallback. |
| Fair comparison | For learned versus fixed, keep the same seed and policy count. Runtime varies by policy. Further gains from pooling, restarts and repair consume extra compute. |
| Tracking | MLflow stores an experiment parent and seven model or control runs. The full 72-trial table, parameters, model and aggregate metrics are logged locally. |
| Inference and serving | Typed [FastAPI](../src/api/main.py) endpoints and an interactive [Streamlit client](../src/dashboard/app.py) solve synthetic or entered puzzles. The API verifies submitted programs independently of model choice. |
| Reproducibility | Locked environments, CPU Docker images, tests, an independent verifier, and separate release snapshots. The [CI workflow](../.github/workflows/ci.yml) runs synthetic checks without competition data. |
| Operations | The [deployment guide](../infra/README.md) covers health checks, model loading, ports, volumes, training and recovery. |

## Interpretation

The reserved 40 puzzles provide a diagnostic for model selection. Practice also informed the design of the 12 policies, so it cannot establish performance on an entirely new puzzle generator. Development cost is optimized directly, which makes the best validation total optimistic. Compare it with the reserved 40 on their own scale. No statistical significance claim is made.

The exact tiny solver is optimal within its stated limit. Larger programs are feasible upper bounds. A lower score than the supplied sample does not establish a winning entry.
