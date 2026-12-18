"""Preserve a verified local notebook run under its score and CSV digest."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

if __package__:
    from .verify_submission import audit
else:
    from verify_submission import audit


FILES = (
    "submission.csv",
    "metrics.json",
    "per_puzzle.csv",
    "practice_policy_costs.csv",
    "practice_oof.csv",
    "router.joblib",
)


def validate_run(puzzles, root):
    """Reject stale metadata or a mixture of files from different notebook runs."""
    report = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    result = audit(puzzles, root / "submission.csv")
    checks = {
        "rows": report["verified_rows"],
        "total": report["scored_totals"]["final"],
        "longest": report["max_length"],
        "sha256": report["submission_sha256"],
    }
    if (
        result != checks
        or hashlib.sha256(puzzles.read_bytes()).hexdigest() != report["data"]["puzzles.csv"]
    ):
        raise ValueError("The manifest, puzzle set and replayed CSV disagree")
    if (
        "model_sha256" in report
        and hashlib.sha256((root / "router.joblib").read_bytes()).hexdigest()
        != report["model_sha256"]
    ):
        raise ValueError("The model does not match the manifest")
    with (root / "per_puzzle.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with (root / "submission.csv").open(newline="", encoding="utf-8") as f:
        programs = {r["id"]: r["program"] for r in csv.DictReader(f)}
    for row in rows:
        raw = programs.pop(row["id"], None)
        if (
            raw is None
            or hashlib.sha256(raw.encode()).hexdigest() != row["program_sha256"]
            or len(json.loads(raw)) != int(row["final"])
        ):
            raise ValueError(f"Program and ledger disagree on {row['id']}")
    if programs:
        raise ValueError("Incomplete per-puzzle ledger")
    for key, total in report["scored_totals"].items():
        if sum(int(row[key]) for row in rows) != total:
            raise ValueError(f"Wrong aggregate for {key}")
    return result


def freeze(puzzles, run, directory):
    """Copy first, verify the copied bytes, then publish a whole directory at once."""
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp) / "files"
        stage.mkdir()
        for name in FILES:
            shutil.copy2(run / name, stage / name)
        result = validate_run(puzzles, stage)
        target = directory / f"{result['total']}-{result['sha256'][:12]}"
        if target.exists():
            if validate_run(puzzles, target) != result:
                raise ValueError("A different release already occupies this path")
        else:
            stage.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/production"))
    parser.add_argument("--puzzles", type=Path, default=Path("data/raw/puzzles.csv"))
    parser.add_argument("--directory", type=Path, default=Path("outputs/releases"))
    opts = parser.parse_args()
    print(freeze(opts.puzzles, opts.run, opts.directory))
