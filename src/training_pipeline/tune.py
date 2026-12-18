"""Optuna selection under the competition cost, with a held-back practice diagnostic."""

import json
import time
import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import train_test_split, StratifiedKFold
from src.solver.engine import binary_program, fixed_policies
from src.training_pipeline.selector import FAMILIES, fit

BASE = dict(n_estimators=320, min_samples_leaf=4, max_features=0.8)


def space(trial, family):
    if family.endswith("trees"):
        return dict(
            n_estimators=trial.suggest_categorical("n_estimators", [64, 128, 256, 320]),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 12),
            max_features=trial.suggest_float("max_features", 0.35, 1.0, step=0.05),
        )
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 30, 150, step=20),
        max_depth=trial.suggest_int("max_depth", 2, 7),
        learning_rate=trial.suggest_float("learning_rate", 0.025, 0.25, log=True),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.55, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 0.1, 15, log=True),
    )
    if family.startswith("lgb"):
        params["num_leaves"] = trial.suggest_int("num_leaves", 5, 31)
        params["min_child_samples"] = trial.suggest_int("min_child_samples", 5, 40)
    else:
        params["min_child_weight"] = trial.suggest_int("min_child_weight", 1, 16)
    if family.endswith("classifier"):
        params["tolerance"] = trial.suggest_int("tolerance", 0, 4)
    return params


def realized(lengths, fallback, selected):
    """Score the best executable recommendation, with the same fallback for every method."""
    safe = np.where(np.isfinite(lengths), lengths, np.inf)
    chosen = np.take_along_axis(safe, np.asarray(selected, dtype=int), axis=1).min(axis=1)
    return np.minimum(chosen, fallback).astype(int)


def split(puzzles, seed):
    families = np.array([p.family for p in puzzles])
    idx = np.arange(len(puzzles))
    dev, holdout = train_test_split(idx, test_size=0.2, random_state=seed, stratify=families)
    kfold = StratifiedKFold(5, shuffle=True, random_state=seed)
    folds = [(dev[train], dev[val]) for train, val in kfold.split(dev, families[dev])]
    return dev, holdout, folds


def tune(puzzles, X, costs, seed, trials, folder):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dev, test, folds = split(puzzles, seed)
    fallback = np.array([len(binary_program(p)) for p in puzzles])
    by_id = pd.DataFrame(
        {"id": [p.id for p in puzzles], "family": [p.family for p in puzzles], "fold": -1}
    )
    for k, (_, v) in enumerate(folds):
        by_id.loc[v, "fold"] = k
    by_id["partition"] = np.where(by_id.fold < 0, "holdout", "development")

    def evaluate(family, params, splits):
        out = np.zeros(len(puzzles), dtype=int)
        for tr, va in splits:
            if family == "fixed":
                route = np.tile(fixed_policies(costs[tr], 2), (len(va), 1))
            else:
                m = fit(family, params, X.iloc[tr], costs[tr], seed)
                route = m.route(X.iloc[va])
            out[va] = realized(costs[va], fallback[va], route)
        return out

    records = []
    attempts = []
    for j, family in enumerate(("fixed", *FAMILIES)):
        if family == "fixed":
            params = {}
        else:
            study = optuna.create_study(
                direction="minimize",
                sampler=optuna.samplers.TPESampler(seed=seed + j, n_startup_trials=min(5, trials)),
            )
            if family == "extra_trees":
                study.enqueue_trial(BASE)

            def objective(trial):
                t = time.perf_counter()
                params = space(trial, family)
                val = int(evaluate(family, params, folds)[dev].sum())
                attempts.append(
                    dict(
                        family=family,
                        trial=trial.number,
                        cv_steps=val,
                        seconds=round(time.perf_counter() - t, 4),
                        params=json.dumps(params, sort_keys=True),
                    )
                )
                return val

            study.optimize(objective, n_trials=trials)
            params = study.best_params
        t = time.perf_counter()
        oof = evaluate(family, params, folds)
        cv = int(oof[dev].sum())
        records.append(
            dict(
                family=family,
                cv_steps=cv,
                params=params,
                cv_seconds=round(time.perf_counter() - t, 3),
            )
        )
        by_id[family] = oof
        print(f"Development · {family:20s} {cv:,} steps", flush=True)
    # Freeze the decision before inspecting the 40 diagnostic rows. Deterministic tie-break.
    winner = min(records, key=lambda r: r["cv_steps"])
    for row in records:
        name = row["family"]
        val = evaluate(name, row["params"], [(dev, test)])
        by_id.loc[test, name] = val[test]
        row["holdout_steps"] = int(val[test].sum())
        row["chosen"] = name == winner["family"]
    by_id.to_csv(folder / "practice_predictions.csv", index=False)
    pd.DataFrame(attempts).to_csv(folder / "trials.csv", index=False)
    result = {
        "seed": seed,
        "trials_per_family": trials,
        "development": len(dev),
        "holdout": len(test),
        "selected": winner["family"],
        "results": records,
    }
    (folder / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def refit(result, X, costs):
    selected = next(r for r in result["results"] if r["chosen"])
    if selected["family"] == "fixed":
        return None
    return fit(selected["family"], selected["params"], X, costs, result["seed"])
