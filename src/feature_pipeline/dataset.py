"""Validate the official schema and build exactly the same features for training and inference."""

import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.solver.engine import features, load_puzzles, require, sha256, policy_costs

BASIC = ["id", "starting_values", "targets", "value_limit", "registers"]
ARMS = list(range(12))
COLUMNS = [f"P{i:02d}" for i in ARMS]


def matrix(puzzles):
    df = pd.DataFrame(map(features, puzzles))
    require(len(df.columns) == 22 and np.isfinite(df.to_numpy()).all(), "invalid feature matrix")
    require(not set(df) & {"id", "family", "design_tier", "lower_bound"}, "metadata leakage")
    return df


def prepare(root: Path):
    raw = root / "data/raw"
    processed = root / "data/processed"
    processed.mkdir(parents=True, exist_ok=True)
    report = {"schema": 1, "files": {}}
    results = []
    for name, kind, count in [
        ("practice_puzzles.csv", "practice", 200),
        ("puzzles.csv", "scored", 1000),
    ]:
        path = raw / name
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            fields = BASIC + (
                ["family", "design_tier", "lower_bound"] if kind == "practice" else []
            )
            require(next(reader) == fields, f"unexpected columns in {name}")
            require(
                all(len(r) == len(fields) and all(r) for r in reader),
                f"missing or extra fields in {name}",
            )
        puzzles = load_puzzles(path, kind, count)
        require(
            all(list(p.goals) == sorted(set(p.goals)) for p in puzzles), "target order or duplicate"
        )
        require(all(len(set(p.start)) == len(p.start) for p in puzzles), "duplicate starting value")
        X = matrix(puzzles)
        X.assign(id=[p.id for p in puzzles]).to_csv(processed / f"{kind}_features.csv", index=False)
        report["files"][name] = dict(
            sha256=sha256(path),
            rows=len(puzzles),
            targets=int(X.n_target.sum()),
            features=len(X.columns),
            missing_at_start=int(X.missing.sum()),
            max_bits=int(X.max_bits.max()),
            tiny=sum(p.limit <= 16 for p in puzzles),
            null_features=int(X.isna().to_numpy().sum()),
        )
        results.append((puzzles, X))
    require(list(results[0][1]) == list(results[1][1]), "feature order")
    (root / "reports").mkdir(exist_ok=True)
    (root / "reports/audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return results


def labels(root, worker, puzzles, seed, threads):
    """Recompute 2,400 labels from our own solver. No participant or sample programs."""
    costs = policy_costs(worker, puzzles, ARMS, seed, threads)
    require(costs.shape == (200, 12) and np.isfinite(costs).any(axis=1).all(), "policy costs")
    frame = pd.DataFrame(costs, columns=COLUMNS, index=[p.id for p in puzzles])
    frame.to_csv(root / "data/processed/search_costs.csv", index_label="id")
    return costs
