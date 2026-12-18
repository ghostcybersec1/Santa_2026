# Data contract

Obtain the [official Santa 2026 files](https://www.kaggle.com/competitions/santa-2026/data) with your authorized Kaggle account. Put all three extracted CSVs directly in `data/raw/`. Create the directory after cloning. No competition data is stored in Git.

| File | Use |
|---|---|
| `practice_puzzles.csv` | 200 rows for generating policy costs, development folds and a reserved diagnostic |
| `puzzles.csv` | 1,000 rows for constructing and replaying the final programs |
| `sample_submission.csv` | Post-export reference score only |

The parser checks column order, IDs, row widths, distinct targets, legal integer ranges, registers and the practice lower bound. Every scored feature is available before solving. No imputation is needed for these inputs. An unscheduled search produces a missing outcome. Training assigns a bounded penalty while evaluation falls back to an executable program.

`make audit` writes `reports/audit.json` and features under `data/processed/`. Training adds `search_costs.csv`. The split manifest is `reports/practice_predictions.csv`. Rows sharing a puzzle always stay together. Raw inputs, derived tables, model weights and candidate files are excluded from Git and Docker layers.
