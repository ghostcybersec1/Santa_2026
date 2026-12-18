"""Standalone, standard-library-only audit. Never imports the solver."""

import argparse
import csv
import hashlib
import json
import operator
from pathlib import Path

OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.floordiv}


def check_row(spec, raw):
    if len(raw.encode("utf-8")) > 131072:
        raise ValueError("JSON cell too large")
    code = json.loads(raw)
    if type(code) is not list or len(code) > 4096:
        raise ValueError("program shape or length")
    registers = dict(enumerate(json.loads(spec["starting_values"])))
    limit = int(spec["value_limit"])
    reached = set(registers.values())
    for k, ins in enumerate(code, 1):
        if not isinstance(ins, list) or len(ins) != 4:
            raise ValueError(f"step {k} malformed")
        op, i, j, dst = ins
        if type(op) is not str or op not in OPS:
            raise ValueError(f"step {k} operator")
        if any(type(index) is not int or index not in range(48) for index in ins[1:]):
            raise ValueError(f"step {k} register")
        if i not in registers or j not in registers:
            raise ValueError(f"step {k} uninitialized register")
        a, b = registers[i], registers[j]
        if op == "/" and a % b:
            raise ValueError(f"step {k} fractional result")
        result = OPS[op](a, b)
        if result <= 0 or result > limit:
            raise ValueError(f"step {k} invalid value")
        registers[dst] = result
        reached.add(result)
    if not reached.issuperset(json.loads(spec["targets"])):
        raise ValueError("missing target")
    return len(code)


def audit(puzzles, submission):
    with Path(puzzles).open(encoding="utf-8-sig", newline="") as f:
        specs = list(csv.DictReader(f, strict=True))
    tasks = {r["id"]: r for r in specs}
    if len(specs) != 1000 or tasks.keys() != {f"scored_{i:04d}" for i in range(1, 1001)}:
        raise ValueError("unexpected puzzle file")
    costs = []
    csv.field_size_limit(131072)
    with Path(submission).open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, strict=True)
        if next(rows, None) != ["id", "program"]:
            raise ValueError("incorrect header")
        for row in rows:
            if len(row) != 2 or row[0] not in tasks:
                raise ValueError(f"unknown, malformed or duplicate row at line {rows.line_num}")
            key, raw = row
            try:
                costs.append(check_row(tasks.pop(key), raw))
            except ValueError as error:
                raise ValueError(f"{key} {error}") from error
    if tasks:
        raise ValueError(f"{len(tasks)} IDs missing")
    return dict(
        rows=len(costs),
        total=sum(costs),
        longest=max(costs),
        sha256=hashlib.sha256(Path(submission).read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", nargs="?", default="outputs/production/submission.csv")
    parser.add_argument("--puzzles", default="data/raw/puzzles.csv")
    options = parser.parse_args()
    print(json.dumps(audit(options.puzzles, options.submission), indent=2))
