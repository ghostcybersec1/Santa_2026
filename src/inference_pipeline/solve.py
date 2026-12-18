"""Bounded, interactive inference. No score claims for arbitrary input beyond replay."""

import json
from pathlib import Path
import joblib
from src.feature_pipeline.dataset import matrix
from src.solver.engine import (
    Puzzle,
    binary_program,
    exact_tiny,
    job_seed,
    replay,
    run_search,
    sha256,
    pick_policies,
)
from src.solver.native import executables


class Calculator:
    def __init__(self, root):
        root = Path(root)
        self.worker = executables(root)[0]
        folder = root / "artifacts"
        evidence = folder / "summary.json"
        self.summary = json.loads(evidence.read_text()) if evidence.is_file() else None
        model = folder / "selector.joblib"
        self.selector = None
        self.mode = "fixed"
        if self.summary and model.is_file():
            if self.summary.get("model_sha256") != sha256(model):
                raise RuntimeError(
                    "Model checksum does not match the release. Rebuild the artifacts."
                )
            self.selector = joblib.load(model)
            self.mode = self.summary["study"]["selected"]

    def solve(self, p: Puzzle):
        base = binary_program(p)
        replay(p, base)
        policies = []
        if p.limit <= 16:
            best = exact_tiny(p)
            method = "exact"
        elif not p.missing:
            best = []
            method = "covered"
        else:
            policies = (
                [1, 2]
                if self.selector is None
                else pick_policies(self.selector, matrix([p]), 2)[0].tolist()
            )
            jobs = [(p, i, job_seed(p, i, 20261219), 1) for i in policies]
            candidates = run_search(self.worker, jobs, 1)
            choices = [(base, "binary")] + [
                (z, f"P{i:02d}") for i, z in zip(policies, candidates) if z is not None
            ]
            best, method = min(choices, key=lambda pair: len(pair[0]))
        trace = replay(p, best, trace=True)
        return {
            "instructions": len(best),
            "baseline": len(base),
            "program": best,
            "selector": self.mode,
            "policies": [f"P{i:02d}" for i in policies],
            "method": method,
            "targets": len(p.goals),
            "initial_hits": sorted(set(p.start) & set(p.goals)),
            "trace": [
                {
                    "step": k,
                    "left": a,
                    "op": op,
                    "right": b,
                    "destination": d,
                    "result": x,
                    "hit": hit,
                }
                for k, a, op, b, d, x, hit in trace
            ],
        }
