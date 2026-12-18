from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from src.solver.engine import Puzzle
from src.training_pipeline.selector import FAMILIES, fit, design
from src.training_pipeline.tune import realized, split
from tools.freeze_run import validate_run


def test_split_before_expansion():
    puzzles = [Puzzle(str(i), (1,), (2,), 10, str(i % 5)) for i in range(200)]
    dev, hold, folds = split(puzzles, 123)
    assert len(dev) == 160 and len(hold) == 40
    assert set(dev).isdisjoint(hold)
    assert sorted(np.concatenate([v for _, v in folds])) == sorted(dev)
    for tr, va in folds:
        assert set(tr).isdisjoint(va)
        assert set(tr) | set(va) == set(dev)
    matrix = design(pd.DataFrame({"a": [2, 3]}))
    assert matrix.shape == (24, 13)
    assert np.array_equal(matrix[:12, 1:], np.eye(12))
    assert np.all(matrix[:12, 0] == 2)


def test_cost_uses_actual_shorter_legal_candidate():
    costs = np.array([[10, np.nan, 11], [20, 16, 10], [np.nan, np.nan, 4]])
    selected = [[1, 2], [0, 1], [0, 1]]
    assert realized(costs, [30, 9, 6], selected).tolist() == [11, 9, 6]


@pytest.mark.parametrize("family", FAMILIES)
def test_competitor_recommends_two_distinct_policies(family):
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(27, 4)), columns=list("abcd"))
    costs = rng.integers(6, 18, size=(27, 12)).astype(float)
    costs[0, 1] = np.nan
    model = fit(family, {"n_estimators": 4}, X, costs, 13)
    choice = model.route(X.iloc[:4])
    assert choice.shape == (4, 2)
    assert ((choice >= 0) & (choice < 12)).all() and (choice[:, 0] != choice[:, 1]).all()
    with pytest.raises(ValueError, match="columns"):
        model.route(X.iloc[:, ::-1])


@pytest.mark.skipif(
    not Path("outputs/production/metrics.json").exists(), reason="run production first"
)
def test_production_is_a_verified_improvement():
    root = Path("outputs/production")
    checked = validate_run(Path("data/raw/puzzles.csv"), root)
    report = json.loads(Path("artifacts/summary.json").read_text())
    assert checked["sha256"] == report["sha256"]
    hist = report["histogram"]
    assert sum(r["count"] for r in hist) == 1000
    program = pd.read_csv(root / "per_puzzle.csv")
    assert (program.final <= program.previous).all()
    assert (program.final <= program.restart).all()
    assert (program.final >= program.missing).all()
    assert (program.portfolio == np.minimum(program.previous, program.restart)).all()
    assert (
        report["study"]["selected"]
        == min(report["study"]["results"], key=lambda r: r["cv_steps"])["family"]
    )
