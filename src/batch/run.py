"""Train, generate, verify and preserve a Santa candidate. No network submission."""

from argparse import ArgumentParser
from pathlib import Path
import time
import os
import numpy as np

from src.feature_pipeline.dataset import prepare, labels
from src.solver.native import executables
from src.training_pipeline.tune import tune, refit
from src.batch.search import ORIGINAL_SEED, Fixed, original, search, combine


class Experiment:
    def __init__(self, root=Path("."), trials=12, threads=5, restart_seed=20261219):
        if not (1 <= trials <= 500 and 1 <= threads <= 32 and 0 <= restart_seed < 2**32):
            raise ValueError("Check trials, worker count or seed")
        self.root = Path(root).resolve()
        self.threads = threads
        self.trials = trials
        self.seed = restart_seed
        self.start = time.monotonic()
        for name in ["artifacts", "reports", "mlruns", "outputs"]:
            (self.root / name).mkdir(parents=True, exist_ok=True)

    def prepare(self):
        (self.practice, self.X), (self.scored, self.Z) = prepare(self.root)
        self.workers = executables(self.root)
        self.costs = labels(self.root, self.workers[0], self.practice, ORIGINAL_SEED, self.threads)
        print(
            f"{self.costs.size:,} attempts, {np.isfinite(self.costs).sum():,} executable",
            flush=True,
        )

    def select(self):
        self.study = tune(
            self.practice, self.X, self.costs, ORIGINAL_SEED, self.trials, self.root / "reports"
        )
        self.router = refit(self.study, self.X, self.costs) or Fixed(self.costs)
        print("Selected on development cost", self.study["selected"], flush=True)

    def generate(self):
        previous = original(
            self.root,
            self.workers,
            self.practice,
            self.X,
            self.scored,
            self.Z,
            self.costs,
            self.threads,
        )
        ledger, candidates, pools = search(
            self.workers,
            self.scored,
            self.Z,
            self.router,
            self.costs,
            self.seed,
            self.threads,
            self.root / "outputs/cache",
        )
        self.programs = combine(
            self.workers[2], self.scored, previous, candidates, pools, ledger, self.threads
        )
        self.ledger = ledger
        print("Verified portfolio", self.ledger.final.sum(), flush=True)

    def release(self):
        from src.batch.release import publish

        return publish(self)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=12, help="Optuna trials per family")
    parser.add_argument("--threads", type=int, default=min(5, os.cpu_count() or 1))
    parser.add_argument("--restart-seed", type=int, default=20261219)
    parser.add_argument("--root", type=Path, default=Path("."))
    experiment = Experiment(**vars(parser.parse_args()))
    experiment.prepare()
    experiment.select()
    experiment.generate()
    print(experiment.release()["submission_sha256"])


if __name__ == "__main__":
    main()
