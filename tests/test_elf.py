import json
from pathlib import Path
import subprocess
import numpy as np
import pytest
from src.solver.engine import (
    Puzzle,
    replay,
    export_submission,
    read_submission,
    exact_tiny,
    binary_program,
    features,
    load_puzzles,
    run_search,
    fixed_policies,
    training_loss,
    polish_all,
    merge_all,
)
from tools.verify_submission import check_row

DEMO = Puzzle("demo", (2, 3), (20, 31), 40)
GOOD = [["*", 1, 1, 2], ["+", 0, 2, 3], ["+", 2, 3, 2], ["+", 3, 2, 2]]


def spec(p):
    return dict(
        starting_values=json.dumps(p.start), targets=json.dumps(p.goals), value_limit=p.limit
    )


def test_coverage_and_overwrite():
    assert replay(DEMO, GOOD) == 4
    assert check_row(spec(DEMO), json.dumps(GOOD)) == 4
    p = Puzzle("test", (7,), (7, 1), 7)
    assert replay(p, [["/", 0, 0, 0]]) == 1
    assert replay(Puzzle("free", (1,), (1,), 1), []) == 0
    assert replay(DEMO, GOOD + [["+", 0, 1, 47]]) == 5
    assert replay(Puzzle("cap", (4,), (16,), 16), [["*", 0, 0, 0]]) == 1


@pytest.mark.parametrize(
    "bad",
    [
        ["-", 1, 1, 2],
        ["-", 0, 1, 2],
        ["/", 1, 0, 2],
        ["*", 2, 2, 0],
        ["+", 47, 0, 1],
        ["+", 48, 0, 1],
        ["+", 1, 1, -1],
        ["+", 2.0, 1, 0],
        ["+", True, 1, 2],
        ["% ", 0, 1, 1],
        ["/", 1, 1],
        ["+", 0, 0, "0"],
        None,
        ["+", 0, 0, 0, 0],
    ],
)
def test_reject_bad_suffix(bad):
    with pytest.raises(ValueError):
        replay(DEMO, GOOD + [bad])
    with pytest.raises(ValueError):
        check_row(spec(DEMO), json.dumps(GOOD + [bad]))


def test_bounds():
    p = Puzzle("large", (10**18,), (10**18,), 10**18)
    with pytest.raises(ValueError):
        replay(p, [["*", 0, 0, 0]])
    p = Puzzle("length", (1,), (1,), 1)
    assert replay(p, [["/", 0, 0, 0]] * 4096) == 4096
    with pytest.raises(ValueError):
        replay(p, [["/", 0, 0, 0]] * 4097)
    assert check_row(spec(p), "[]".ljust(131072)) == 0
    with pytest.raises(ValueError):
        check_row(spec(p), "[]".ljust(131073))


def test_search_oracle():
    p = Puzzle("example", (3,), (1, 2, 5, 8), 9)
    assert replay(p, exact_tiny(p)) == 4
    for start in range(1, 10):
        for goal in range(1, 10):
            p = Puzzle("grid", (start,), tuple(sorted({start, goal})), 10)
            assert replay(p, exact_tiny(p)) <= replay(p, binary_program(p))
    with pytest.raises(ValueError):
        replay(DEMO, GOOD[:-1])


def test_serialization(tmp_path):
    file = tmp_path / "submission.csv"
    assert export_submission(file, [DEMO], [GOOD]).tolist() == [4]
    assert read_submission(file, [DEMO]).tolist() == [4]
    original = file.read_text()
    with pytest.raises(ValueError):
        export_submission(file, [DEMO], [GOOD[:-1]])
    assert file.read_text() == original
    for text in [
        original + original.splitlines()[1] + "\n",
        "id,program\n",
        "program,id\n",
        original.replace("demo", "missing"),
    ]:
        file.write_text(text)
        with pytest.raises(ValueError):
            read_submission(file, [DEMO])


def test_leakage_and_penalties():
    other = Puzzle("unrelated", DEMO.start, DEMO.goals, DEMO.limit, "shared")
    assert features(other) == features(DEMO)
    a = np.array([[9.0, 10.0, np.nan], [8.0, 7.0, 11.0]])
    assert training_loss(a).tolist() == [[0, 1, 9], [1, 0, 4]]
    assert fixed_policies(a, 2) == [0, 1]


def test_native_replay_and_determinism(tmp_path):
    binpaths = []
    for name in ["elf_search", "elf_polish"]:
        exe = tmp_path / name
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-fopenmp", f"src/solver/{name}.cpp", "-o", str(exe)],
            check=True,
        )
        binpaths.append(exe)
    synthetic = [
        DEMO,
        Puzzle("mixed", (3, 11, 20), (659, 1331, 13845, 16673, 49000), 50000),
        Puzzle("long", (5, 7), (10000000009, 991392410001, 10**18 - 1), 10**18),
    ]
    jobs = [(p, i, 2026, 1) for p in synthetic for i in range(12)]
    a = run_search(binpaths[0], jobs, 1)
    b = run_search(binpaths[0], jobs, 3)
    assert a == b and all(v is not None for v in a)
    ps = [p for p, *_ in jobs]
    changed = polish_all(binpaths[1], ps, a, 2026, 2, rounds=2)
    for p, old, new in zip(ps, a, changed):
        assert replay(p, new) <= replay(p, old)


def test_combine_verified_branches(tmp_path):
    exe = tmp_path / "elf_merge"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-fopenmp", "src/solver/elf_merge.cpp", "-o", str(exe)],
        check=True,
    )
    p = Puzzle("transfer", (2, 3), (16, 30), 40)
    # The original needs 4, 16, 6, 36, 30. An alternative reveals the value 32.
    base = [["*", 0, 0, 2], ["*", 2, 2, 3], ["*", 0, 1, 4], ["*", 4, 4, 5], ["-", 5, 4, 6]]
    donor = base[:2] + [["+", 3, 3, 4], ["-", 4, 0, 5], ["+", 0, 0, 2], ["+", 0, 0, 2]]
    assert replay(p, base) == 5 and replay(p, donor) == 6
    pools = [[{1: donor, 2: None}]]
    out = merge_all(exe, [p], [base], pools, 1)
    assert replay(p, out[0]) == 4
    assert out == merge_all(exe, [p], [base], pools, 3)
    with pytest.raises(ValueError):
        merge_all(exe, [p], [base], [[{1: donor[:-3]}]], 1)


@pytest.mark.skipif(not Path("data/raw/puzzles.csv").exists(), reason="requires official data")
def test_input_contract():
    p = load_puzzles("data/raw/puzzles.csv", "scored", 1000)
    assert sum(len(x.missing) for x in p) == 26898
    assert max(replay(x, binary_program(x)) for x in p) <= 4096
