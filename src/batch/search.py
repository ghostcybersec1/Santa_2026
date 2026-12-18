"""Generate independent candidate programs, then keep verified improvements puzzle by puzzle."""

import csv
import hashlib
import tempfile
import json
from pathlib import Path
import numpy as np
from src.solver.engine import (
    construct,
    refine,
    polish_all,
    merge_all,
    fit_router,
    sha256,
    fixed_policies,
    replay,
    require,
)
from src.solver.native import SOURCE, NAMES
from tools.freeze_run import validate_run

ORIGINAL_SEED = 20261218


class Fixed:
    def __init__(self, lengths):
        self.pair = fixed_policies(lengths, 2)

    def predict(self, X):
        result = np.ones((len(X), 12))
        result[:, self.pair] = 0
        return result


def rewrite_cache(cache, worker, puzzles, parents, settings, operation):
    """Checkpoint verified rewrites by ordered parent content, binary and effort."""
    digest = hashlib.sha256(sha256(worker).encode())
    digest.update(repr((settings, puzzles)).encode())
    digest.update(json.dumps(parents, separators=(",", ":")).encode())
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / (digest.hexdigest() + ".json")
    if path.exists():
        out = json.loads(path.read_text())
    else:
        out = operation()
    require(len(out) == len(puzzles), "incomplete rewrite checkpoint")
    for p, parent, child in zip(puzzles, parents, out):
        require(replay(p, child) <= len(parent), "regression in rewrite checkpoint")
    if not path.exists():
        with tempfile.NamedTemporaryFile(mode="w", dir=cache, delete=False) as f:
            json.dump(out, f, separators=(",", ":"))
        Path(f.name).replace(path)
    return out


def search(workers, puzzles, Z, model, costs, seed, threads, cache):
    engine, polisher, merger = workers
    ledger, programs, routes, first = construct(
        engine, puzzles, Z, model, costs, seed, threads, 2, cache
    )
    print(
        "Fixed / learned / pooled",
        *ledger[["fixed", "learned", "union"]].sum().tolist(),
        flush=True,
    )
    refined, arms, failures, second = refine(
        engine, puzzles, ledger, programs, routes, seed, threads, cache, passes=1, extra=1
    )
    ledger["refined"] = list(map(len, refined))
    ledger["refined_policy"] = arms
    ledger["refine_unscheduled"] = failures
    print("Refined", ledger.refined.sum(), flush=True)
    polished = rewrite_cache(
        cache / "rewrites",
        polisher,
        puzzles,
        refined,
        (seed, 3),
        lambda: polish_all(polisher, puzzles, refined, seed, threads, rounds=3),
    )
    ledger["polished"] = list(map(len, polished))
    merged = merge_all(merger, puzzles, polished, [first, second], threads)
    ledger["restart"] = list(map(len, merged))
    print("After local rewrites", ledger.restart.sum(), flush=True)
    return ledger, merged, [first, second]


def original(root, workers, practice, X, scored, Z, costs, threads):
    """Use our verified baseline if available or regenerate it directly from the official inputs."""
    base = root / "outputs/baseline"
    if (base / "metrics.json").is_file():
        meta = json.loads((base / "metrics.json").read_text())
        compatible = (
            meta["settings"]["seed"] == ORIGINAL_SEED
            and meta["settings"]["polish_rounds"] == 3
            and meta["settings"]["width"] == 2
            and all(
                meta["sources"].get(f"{name}.cpp") == sha256(SOURCE / f"{name}.cpp")
                for name in NAMES
            )
            and all(
                meta["data"].get(name) == sha256(root / "data/raw" / name)
                for name in ("practice_puzzles.csv", "puzzles.csv")
            )
        )
        if compatible:
            validate_run(root / "data/raw/puzzles.csv", base)
            with (base / "submission.csv").open(newline="") as handle:
                programs = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(handle)}
            return [programs[p.id] for p in scored]
    print("Building original Extra Trees search from scratch", flush=True)
    return search(
        workers,
        scored,
        Z,
        fit_router(X, costs, ORIGINAL_SEED),
        costs,
        ORIGINAL_SEED,
        threads,
        base / "cache",
    )[1]


def combine(merger, puzzles, previous, restart, pools, ledger, threads):
    """A losing program can still contain useful values. Only replayed improvements survive."""
    require(len(puzzles) == len(previous) == len(restart) == len(ledger), "incomplete program set")
    ledger["previous"] = [replay(p, z) for p, z in zip(puzzles, previous)]
    winners = []
    donors = []
    for a, b in zip(previous, restart):
        old, new = sorted((a, b), key=len)
        winners.append(old)
        donors.append({0: new})
    ledger["portfolio"] = list(map(len, winners))
    improved = merge_all(merger, puzzles, winners, [donors, *pools], threads)
    ledger["final"] = [replay(p, z) for p, z in zip(puzzles, improved)]
    require(
        (ledger.final <= ledger[["previous", "restart"]].min(axis=1)).all(), "regressed program"
    )
    require((ledger.final >= ledger.missing).all(), "broken lower bound")
    return improved
