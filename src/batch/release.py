"""Verify written bytes before publishing private programs and aggregate service evidence."""

import hashlib
from importlib.metadata import version
from pathlib import Path
import json
import platform
import shutil
import tempfile
import time
import joblib
import numpy as np

from src.solver.engine import export_submission, read_submission, sha256, require
from src.solver.native import NAMES, SOURCE
from src.training_pipeline.tracking import track
from tools.freeze_run import FILES, freeze, validate_run
from tools.verify_submission import audit

STAGES = (
    "official_sample",
    "baseline",
    "fixed",
    "learned",
    "union",
    "refined",
    "polished",
    "restart",
    "previous",
    "portfolio",
    "final",
)


def atomic_copy(source, dest):
    tmp = dest.with_suffix(dest.suffix + ".next")
    shutil.copy2(source, tmp)
    tmp.replace(dest)


def aggregate(ledger, meta, study):
    gain = ledger.previous - ledger.final
    bins = np.arange(0, max(400, int(ledger.final.max()) + 25), 25)
    hist, edges = np.histogram(ledger.final, bins=bins)
    mask = ledger.max_bits > 50
    return {
        "schema": 1,
        "title": "Santa 2026",
        "scored_totals": meta["scored_totals"],
        "verified_rows": len(ledger),
        "longest": int(ledger.final.max()),
        "median": float(ledger.final.median()),
        "sha256": meta["submission_sha256"],
        "model_sha256": meta["model_sha256"],
        "improved_rows": int((gain > 0).sum()),
        "best_gain": int(gain.max()),
        "large_targets": {
            "puzzles": int(mask.sum()),
            "steps": int(ledger.loc[mask, "final"].sum()),
        },
        "learned_wins": meta["learned_wins"],
        "learned_losses": meta["learned_losses"],
        "histogram": [
            dict(start=int(a), end=int(b - 1), count=int(n))
            for a, b, n in zip(edges, edges[1:], hist)
        ],
        "study": study,
    }


def publish(exp):
    root = exp.root
    raw = root / "data/raw"
    output = root / "outputs"
    ledger = exp.ledger.copy()
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        csv = stage / "submission.csv"
        verified = export_submission(csv, exp.scored, exp.programs)
        require(np.array_equal(verified, ledger.final.to_numpy()), "CSV lengths differ")
        checked = audit(raw / "puzzles.csv", csv)
        ledger["official_sample"] = read_submission(raw / "sample_submission.csv", exp.scored)
        ledger["max_bits"] = exp.Z.max_bits
        ledger["overhead"] = ledger.final - ledger.missing
        ledger["program_sha256"] = [
            hashlib.sha256(json.dumps(r, separators=(",", ":")).encode()).hexdigest()
            for r in exp.programs
        ]
        ledger.to_csv(stage / "per_puzzle.csv", index=False)
        shutil.copy2(root / "data/processed/search_costs.csv", stage / "practice_policy_costs.csv")
        shutil.copy2(root / "reports/practice_predictions.csv", stage / "practice_oof.csv")
        joblib.dump(exp.router, stage / "router.joblib", compress=3)
        files = ["puzzles.csv", "practice_puzzles.csv", "sample_submission.csv"]
        meta = {
            "objective": "minimum total legal instructions",
            "scored_totals": {c: int(ledger[c].sum()) for c in STAGES},
            "settings": {
                "training_seed": exp.study["seed"],
                "restart_seed": exp.seed,
                "threads": exp.threads,
                "trials_per_family": exp.trials,
                "width": 2,
                "polish_rounds": 3,
            },
            "selected": exp.study["selected"],
            "data": {f: sha256(raw / f) for f in files},
            "versions": {
                "python": platform.python_version(),
                **{
                    k: version(k)
                    for k in [
                        "scikit-learn",
                        "numpy",
                        "pandas",
                        "lightgbm",
                        "xgboost-cpu",
                        "optuna",
                        "mlflow",
                    ]
                },
            },
            "sources": {f"{n}.cpp": sha256(SOURCE / f"{n}.cpp") for n in NAMES},
            "model_sha256": sha256(stage / "router.joblib"),
            "submission_sha256": checked["sha256"],
            "verified_rows": checked["rows"],
            "max_length": checked["longest"],
            "learned_wins": int((ledger.learned < ledger.fixed).sum()),
            "learned_losses": int((ledger.learned > ledger.fixed).sum()),
            "unscheduled": {
                "practice": int(np.isnan(exp.costs).sum()),
                "scored": int(ledger.unscheduled.sum()),
                "refined": int(ledger.refine_unscheduled.sum()),
            },
            "run_seconds": round(time.monotonic() - exp.start, 2),
        }
        require(checked["total"] == meta["scored_totals"]["final"], "independent score mismatch")
        summary = aggregate(ledger, meta, exp.study)
        meta["mlflow_run_id"] = track(root, exp.study, meta, stage)
        (stage / "metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        snapshot = freeze(raw / "puzzles.csv", stage, output / "releases")
        live = output / "production"
        live.mkdir(exist_ok=True)
        if (live / "metrics.json").exists():
            current = validate_run(raw / "puzzles.csv", live)
            if current["total"] < checked["total"]:
                print(
                    "The current release is shorter. Saved the challenger separately at", snapshot
                )
                return meta
        for name in FILES:
            atomic_copy(stage / name, live / name)
        atomic_copy(stage / "router.joblib", root / "artifacts/selector.joblib")
        atomic_copy(stage / "summary.json", root / "artifacts/summary.json")
        validate_run(raw / "puzzles.csv", live)
        print("Frozen release", snapshot.name, flush=True)
        return meta
