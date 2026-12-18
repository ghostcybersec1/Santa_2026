"""Cross-check the materialized notebook release when the official files are present."""

import ast
import csv
import hashlib
import json
import shutil
from pathlib import Path

import nbformat
import pytest

from tools.verify_submission import audit
from tools.freeze_run import FILES, freeze

OUT = Path("outputs/baseline")


@pytest.mark.skipif(not (OUT / "metrics.json").exists(), reason="execute the notebook first")
def test_release():
    report = json.loads((OUT / "metrics.json").read_text())
    submission = OUT / "submission.csv"
    result = audit("data/raw/puzzles.csv", submission)
    assert result["rows"] == report["verified_rows"] == 1000
    assert result["sha256"] == report["submission_sha256"]
    assert result["total"] == report["scored_totals"]["final"]
    assert result["longest"] == report["max_length"]
    for name, digest in report["data"].items():
        assert hashlib.sha256((Path("data/raw") / name).read_bytes()).hexdigest() == digest
    for name, digest in report["sources"].items():
        assert hashlib.sha256((Path("src/solver") / name).read_bytes()).hexdigest() == digest
    with (OUT / "per_puzzle.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["id"] for r in rows}) == 1000
    for column, total in report["scored_totals"].items():
        assert sum(int(r[column]) for r in rows) == total
    with submission.open(newline="") as f:
        hashes = {
            r["id"]: hashlib.sha256(r["program"].encode()).hexdigest() for r in csv.DictReader(f)
        }
    assert sum(int(r["final"]) < int(r["polished"]) for r in rows) == report["recombination_wins"]
    for row in rows:
        assert hashes[row["id"]] == row["program_sha256"]
        assert int(row["union"]) == min(int(row["fixed"]), int(row["learned"]))
        assert int(row["missing"]) <= int(row["final"]) <= int(row["polished"])
        assert int(row["polished"]) <= int(row["refined"]) <= int(row["union"])


def test_embedded_sources_match():
    book = nbformat.read("notebooks/01_elf_calculator.ipynb", as_version=4)
    nbformat.validate(book)
    for name in ["elf_search.cpp", "elf_polish.cpp", "elf_merge.cpp"]:
        assert any((Path("src/solver") / name).read_text() in c.source for c in book.cells)

    def definitions(source):
        return {
            node.name: ast.dump(node)
            for node in ast.parse(source).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        }

    expected = definitions(Path("src/solver/engine.py").read_text())
    embedded = {}
    for cell in book.cells:
        if cell.cell_type == "code":
            embedded.update(definitions(cell.source))
            assert not any(out.output_type == "error" for out in cell.outputs)
    assert all(embedded.get(name) == code for name, code in expected.items())


@pytest.mark.skipif(not (OUT / "metrics.json").exists(), reason="execute the notebook first")
def test_snapshot_rejects_mismatched_manifest(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    for name in FILES:
        shutil.copy2(OUT / name, run / name)
    manifest = run / "metrics.json"
    data = json.loads(manifest.read_text())
    data["scored_totals"]["final"] -= 1
    manifest.write_text(json.dumps(data))
    snapshots = tmp_path / "snapshots"
    with pytest.raises(ValueError, match="disagree"):
        freeze(Path("data/raw/puzzles.csv"), run, snapshots)
    assert list(snapshots.iterdir()) == []
