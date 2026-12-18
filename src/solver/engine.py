"""Independent Elf Calculator verifier, policy features and experiment runner."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from itertools import combinations_with_replacement
from collections import deque
import csv
import hashlib
import json
import math
import os
import subprocess
import time  # noqa: F401 - used by the embedded notebook timer

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold


@dataclass(frozen=True)
class Puzzle:
    id: str
    start: tuple[int, ...]
    goals: tuple[int, ...]
    limit: int
    family: str = ""

    @property
    def missing(self):
        return set(self.goals).difference(self.start)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_puzzles(path, kind, count):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, strict=True))
    out = []
    for r in rows:
        p = Puzzle(
            r["id"],
            tuple(json.loads(r["starting_values"])),
            tuple(json.loads(r["targets"])),
            int(r["value_limit"]),
            r.get("family", ""),
        )
        require(1 <= len(p.start) <= 48 and int(r["registers"]) == 48, p.id)
        require(1 <= p.limit <= 10**18 and len(p.goals) > 0, p.id)
        require(all(type(v) is int and 0 < v <= p.limit for v in p.start + p.goals), p.id)
        if kind == "practice":
            require(int(r["lower_bound"]) == len(p.missing), p.id)
        out.append(p)
    require(
        sorted(p.id for p in out) == [f"{kind}_{j:04d}" for j in range(1, count + 1)],
        "Check the puzzle ID set and duplicate records",
    )
    return sorted(out, key=lambda p: p.id)


def replay(p, program, trace=False):
    """Validate all operations with Python integers, including the suffix after coverage."""
    require(type(program) is list and len(program) <= 4096, f"{p.id} program size or type")
    regs = list(p.start) + [None] * (48 - len(p.start))
    missing = p.missing
    events = []
    for k, row in enumerate(program, 1):
        if type(row) is not list or len(row) != 4:
            raise ValueError(f"{p.id} step {k} invalid instruction")
        op, i, j, d = row
        if not all(type(v) is int and 0 <= v < 48 for v in (i, j, d)):
            raise ValueError(f"{p.id} step {k} invalid register")
        a, b = regs[i], regs[j]
        if a is None or b is None:
            raise ValueError(f"{p.id} step {k} undefined read")
        if op == "+":
            x = a + b
        elif op == "-":
            x = a - b
        elif op == "*":
            x = a * b
        elif op == "/" and a % b == 0:
            x = a // b
        else:
            raise ValueError(f"{p.id} step {k} invalid operator or division")
        if not 0 < x <= p.limit:
            raise ValueError(f"{p.id} step {k} arithmetic outside bounds")
        if trace:
            events.append((k, a, op, b, d, x, x in missing))
        regs[d] = x
        missing.discard(x)
    if missing:
        raise ValueError(f"{p.id} missing targets {sorted(missing)[:5]}")
    return events if trace else len(program)


def read_submission(path, puzzles):
    expected = {p.id: p for p in puzzles}
    csv.field_size_limit(131072)
    results = {}
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, strict=True)
        require(next(reader, None) == ["id", "program"], "CSV header")
        for record in reader:
            require(len(record) == 2, f"row {reader.line_num} width")
            key, raw = record
            require(key in expected and key not in results, f"duplicate or unknown {key}")
            require(len(raw.encode("utf-8")) <= 131072, f"{key} program size")
            results[key] = replay(expected[key], json.loads(raw))
    require(results.keys() == expected.keys(), "missing CSV rows")
    return np.array([results[p.id] for p in puzzles], dtype=int)


def export_submission(path, puzzles, programs):
    """Read the actual on-disk CSV back before replacing the last known good file."""
    path = Path(path)
    require(len(puzzles) == len(programs), "row count")
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "program"])
        for p, program in zip(puzzles, programs):
            writer.writerow([p.id, json.dumps(program, separators=(",", ":"))])
    scores = read_submission(tmp, puzzles)
    require(scores.tolist() == list(map(len, programs)), "round-trip mismatch")
    tmp.replace(path)
    return scores


def binary_program(p):
    """Independent fallback. One fixed unit and one accumulator suffice."""
    prog = []
    if not p.missing:
        return prog
    if 1 not in p.start:
        prog.append(["/", 0, 0, 0])
        unit = 0
    else:
        unit = p.start.index(1)
    dst = 1 if unit == 0 else 0
    for t in sorted(p.missing - {1}):
        r = unit
        for bit in bin(t)[3:]:
            prog.append(["+", r, r, dst])
            if bit == "1":
                prog.append(["+", dst, unit, dst])
            r = dst
    return prog


def exact_tiny(p):
    """BFS over value sets. All possible values fit in the register file here."""
    require(p.limit <= 16, "tiny BFS is intentionally bounded")
    initial = frozenset(p.start)
    target = set(p.goals)
    todo, prev = deque([initial]), {initial: None}
    while todo:
        state = todo.popleft()
        if target <= state:
            edges = []
            while prev[state] is not None:
                state, edge = prev[state]
                edges.append(edge)
            slots = {v: i for i, v in enumerate(p.start)}
            free = iter(i for i in range(48) if i not in slots.values())
            prog = []
            for v, op, a, b in reversed(edges):
                slots[v] = next(free)
                prog.append([op, slots[a], slots[b], slots[v]])
            return prog
        for a, b in combinations_with_replacement(sorted(state), 2):
            for v, op, l, r in (
                (a + b, "+", a, b),
                (b - a, "-", b, a),
                (a * b, "*", a, b),
                (b // a if b % a == 0 else 0, "/", b, a),
            ):
                if 0 < v <= p.limit and v not in state:
                    child = state | {v}
                    if child not in prev:
                        prev[child] = state, (v, op, l, r)
                        todo.append(child)
    raise ValueError("unreachable tiny puzzle")


def features(p):
    """Numeric structure only. Excludes ID, family, tier and external programs."""
    t, s = sorted(p.goals), sorted(p.start)
    bits = np.array([x.bit_length() for x in t])
    near, scale, squares, corrections, overlaps = [], [], [], [], set()
    for i, x in enumerate(t):
        root = math.isqrt(x)
        err = min(x - root * root, (root + 1) ** 2 - x)
        squares.append(math.log2(1 + err) / max(1, x.bit_length()))
        gap = min((abs(x - a) for a in t[:i]), default=x)
        near.append(gap < max(4, x // 100000))
        residues = []
        for a in t[:i]:
            q = (x + a // 2) // a
            if 2 <= q <= 2048 and q * a <= p.limit:
                residues.append(abs(x - q * a))
        scale.append(min(residues, default=x) <= 1024)
        corrections.append(min(min(x % a, (-x) % a) for a in s if a > 1) if s[-1] > 1 else 0)
        for b in s:
            if b > 1:
                overlaps.add((b, x // b))
    return dict(
        n_start=len(s),
        n_target=len(t),
        missing=len(p.missing),
        start_max_bits=s[-1].bit_length(),
        start_min=s[0],
        start_mean_bits=np.mean([a.bit_length() for a in s]),
        unit=int(1 in s),
        start_gcd=math.gcd(*s),
        max_bits=max(bits),
        mean_bits=bits.mean(),
        min_bits=min(bits),
        bit_sd=bits.std(),
        span_bits=int(bits[-1] - bits[0]),
        log_room=math.log2(p.limit / t[-1]),
        near_cap=np.mean([x * 4 > 3 * p.limit for x in t]),
        short_gap=np.mean(near),
        small_scale=np.mean(scale),
        square_error=np.mean(squares),
        correction=np.mean(corrections),
        quotient_overlap=1 - len(overlaps) / max(1, len(t) * sum(a > 1 for a in s)),
        start_divides=np.mean([any(a > 1 and x % a == 0 for a in s) for x in t]),
        smooth=np.mean([sum(x % a == 0 for a in (2, 3, 5, 7, 11, 13, 17)) for x in t]),
    )


def run_search(exe, tasks, threads, batch=128):
    """One job = one puzzle, solver policy, seed, number of improvement sweeps."""
    results = []
    for off in range(0, len(tasks), batch):
        chunk = tasks[off : off + batch]
        lines = [
            " ".join(
                map(
                    str,
                    (arm, seed, passes, p.limit, len(p.start), len(p.goals), *p.start, *p.goals),
                )
            )
            for p, arm, seed, passes in chunk
        ]
        proc = subprocess.run(
            [str(Path(exe).resolve())],
            input="\n".join(lines) + "\n",
            capture_output=True,
            check=True,
            text=True,
            env={**os.environ, "OMP_NUM_THREADS": str(threads)},
        )
        out = proc.stdout.splitlines()
        require(len(out) == len(chunk), "native batch size")
        for (p, arm, seed, passes), line in zip(chunk, out):
            if line == "4097":
                results.append(None)  # unschedulable graph, keep verified alternatives
                continue
            tokens = line.split()
            require(tokens and tokens[0].isdigit(), f"{p.id} native error {line[:120]}")
            require(len(tokens) == 1 + 4 * int(tokens[0]), "native instruction count")
            program = [
                [tokens[k], *map(int, tokens[k + 1 : k + 4])] for k in range(1, len(tokens), 4)
            ]
            replay(p, program)
            results.append(program)
    return results


def job_seed(p, arm, base):
    key = f"{base}/{p.id}/{arm}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def policy_costs(exe, puzzles, arms, seed, threads):
    tasks = [(p, a, job_seed(p, a, seed), 0) for p in puzzles for a in arms]
    results = run_search(exe, tasks, threads)
    rows = np.array([len(r) if r is not None else np.nan for r in results])
    rows = rows.reshape(len(puzzles), len(arms))
    require(np.isfinite(rows).any(axis=1).all(), "no schedulable policy")
    return rows


def training_loss(lengths):
    """A failed allocation gets a bounded training penalty, never a score."""
    maximum = np.nanmax(lengths, axis=1, keepdims=True)
    safe = np.where(np.isfinite(lengths), lengths, maximum + 8)
    return safe - safe.min(axis=1, keepdims=True)


def fit_router(X, lengths, seed):
    loss = training_loss(lengths)
    # Retain differences in instruction units. Center each individual task.
    model = ExtraTreesRegressor(
        n_estimators=320, min_samples_leaf=4, max_features=0.8, random_state=seed, n_jobs=1
    )
    return model.fit(X, loss - loss.mean(axis=1, keepdims=True))


def pick_policies(model, X, k):
    return np.argsort(model.predict(X), axis=1, kind="stable")[:, :k]


def fixed_policies(lengths, k):
    """Forward selection of a complementary constant portfolio on training rows."""
    loss = training_loss(lengths)
    best = np.full(len(loss), np.inf)
    chosen = []
    for _ in range(k):
        score = np.minimum(best[:, None], loss).sum(axis=0)
        score[chosen] = np.inf
        j = int(score.argmin())
        chosen.append(j)
        best = np.minimum(best, loss[:, j])
    return chosen


def evaluate_router(X, lengths, fallback, seed, k):
    """Each policy on a held-out puzzle was chosen without its search results."""
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    out = np.zeros((len(X), 5), dtype=int)
    raw = np.where(np.isfinite(lengths), lengths, np.inf)
    cost = np.minimum(raw, np.array(fallback)[:, None])
    for tr, va in folds.split(X):
        model = fit_router(X.iloc[tr], lengths[tr], seed)
        predicted = pick_policies(model, X.iloc[va], k)
        fixed = fixed_policies(lengths[tr], k)
        v = cost[va]
        selected = np.take_along_axis(v, predicted, axis=1)
        out[va] = np.column_stack(
            (
                v[:, fixed[0]],
                selected[:, 0],
                v[:, fixed].min(axis=1),
                selected.min(axis=1),
                v.min(axis=1),
            )
        )
    return pd.DataFrame(
        out, columns=["Fixed 1", "Learned 1", f"Fixed {k}", f"Learned {k}", "All policies"]
    )


def solve_batch(exe, puzzles, plans, seed, passes, threads, cache=None):
    """Run specified policies and optionally cache by executable, input and search settings."""
    import gzip

    results = [dict() for p in puzzles]
    jobs = [
        (i, int(a))
        for i, row in enumerate(plans)
        for a in sorted(set(row))
        if puzzles[i].limit > 16
    ]
    signature = hashlib.sha256(Path(exe).read_bytes()).hexdigest()
    if cache is not None:
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
    for offset in range(0, len(jobs), 96):
        batch = jobs[offset : offset + 96]
        tasks = [(puzzles[i], a, job_seed(puzzles[i], a, seed), passes) for i, a in batch]
        key = hashlib.sha256((signature + repr(tasks)).encode()).hexdigest()
        path = cache / (key + ".json.gz") if cache is not None else None
        if path and path.is_file():
            with gzip.open(path, "rt") as f:
                candidates = json.load(f)
            require(len(candidates) == len(batch), "cache entry incomplete")
            for (p, *_), prog in zip(tasks, candidates):
                if prog is not None:
                    replay(p, prog)
        else:
            candidates = run_search(exe, tasks, threads)
            if path:
                tmp = path.with_suffix(".tmp")
                with gzip.open(tmp, "wt", compresslevel=2) as f:
                    json.dump(candidates, f, separators=(",", ":"))
                tmp.replace(path)
        for (i, a), prog in zip(batch, candidates):
            results[i][a] = prog
    return results


def initial_programs(puzzles):
    programs = []
    for p in puzzles:
        prog = exact_tiny(p) if p.limit <= 16 else binary_program(p)
        replay(p, prog)
        programs.append(prog)
    return programs


def choose(pool, allowed, fallback):
    candidates = [(len(fallback), -1, fallback)]
    for a in allowed:
        prog = pool[int(a)]
        if prog is not None:
            candidates.append((len(prog), int(a), prog))
    return min(candidates, key=lambda t: (t[0], t[1]))


def construct(exe, puzzles, X, model, lengths, seed, threads, width, cache):
    base = initial_programs(puzzles)
    predicted = pick_policies(model, X, width)
    fixed = fixed_policies(lengths, width)
    union = [
        sorted(set(row) | set(fixed)) if p.limit > 16 else [] for p, row in zip(puzzles, predicted)
    ]
    candidates = solve_batch(exe, puzzles, union, seed, 0, threads, cache)
    table, winners = [], []
    for i, p in enumerate(puzzles):
        ml = predicted[i].tolist() if p.limit > 16 else []
        ref = fixed if p.limit > 16 else []
        fixed_len = choose(candidates[i], ref, base[i])[0]
        ml_len = choose(candidates[i], ml, base[i])[0]
        size, arm, program = choose(candidates[i], union[i], base[i])
        winners.append(program)
        table.append(
            dict(
                id=p.id,
                missing=len(p.missing),
                baseline=len(base[i]),
                fixed=fixed_len,
                learned=ml_len,
                union=size,
                selected=arm,
                route=" ".join(map(str, ml)),
                unscheduled=sum(a is None for a in candidates[i].values()),
            )
        )
    return pd.DataFrame(table), winners, predicted, candidates


def refine(
    exe,
    puzzles,
    table,
    programs,
    route,
    seed,
    threads,
    cache,
    passes=1,
    extra=0,
    use_incumbent=True,
):
    """Try wider searches and retain each previous program unless strictly beaten."""
    plans = []
    for p, prev, row in zip(puzzles, table.selected, route):
        opts = ([int(prev)] if use_incumbent and prev >= 0 else []) + list(map(int, row))
        plans.append(list(dict.fromkeys(opts))[: 1 + extra] if p.limit > 16 else [])
    pools = solve_batch(exe, puzzles, plans, seed, passes, threads, cache)
    winners, arms, failed = [], [], []
    for pool, allowed, prog, prev in zip(pools, plans, programs, table.selected):
        _, arm, candidate = choose(pool, allowed, prog)
        winners.append(candidate)
        arms.append(int(prev) if arm < 0 else arm)
        failed.append(sum(p is None for p in pool.values()))
    return winners, arms, failed, pools


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def polish_all(exe, puzzles, programs, seed, threads, rounds=1):
    """Round-trip the chosen executable before and after a graph exchange."""

    def job(i, p, prog):
        return [
            job_seed(p, 0, seed),
            rounds,
            p.limit,
            len(p.start),
            len(p.goals),
            len(prog),
            *p.start,
            *p.goals,
            *(x for ins in prog for x in ins),
        ]

    return improve_batches(exe, puzzles, programs, threads, job)


def merge_all(exe, puzzles, programs, pools, threads):
    """Pool values only within one puzzle. Each alternative must pass replay."""
    require(all(len(pool) == len(puzzles) for pool in pools), "archive size")

    def job(i, p, prog):
        donors = [z for pool in pools for z in pool[i].values() if z is not None]
        data = [p.limit, len(p.start), len(p.goals), 1 + len(donors), *p.start, *p.goals]
        for parent in [prog, *donors]:
            replay(p, parent)
            data.append(len(parent))
            data.extend(x for ins in parent for x in ins)
        return data

    return improve_batches(exe, puzzles, programs, threads, job)


def improve_batches(exe, puzzles, programs, threads, job):
    require(len(puzzles) == len(programs), "program count")
    output = list(programs)
    for offset in range(0, len(puzzles), 64):
        jobs, indices = [], []
        for i in range(offset, min(offset + 64, len(puzzles))):
            p, prog = puzzles[i], programs[i]
            if p.limit <= 16 or len(prog) == len(p.missing):
                continue
            replay(p, prog)
            jobs.append(" ".join(map(str, job(i, p, prog))))
            indices.append(i)
        if not jobs:
            continue
        proc = subprocess.run(
            [str(Path(exe).resolve())],
            input="\n".join(jobs) + "\n",
            text=True,
            capture_output=True,
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": str(threads)},
        )
        lines = proc.stdout.splitlines()
        require(len(lines) == len(jobs), "polish batch size")
        for i, line in zip(indices, lines):
            if line == "4097":
                continue
            tokens = line.split()
            require(
                tokens[0].isdigit() and len(tokens) == 1 + 4 * int(tokens[0]),
                f"bad repair for {puzzles[i].id} {line[:70]}",
            )
            candidate = [
                [tokens[k], *map(int, tokens[k + 1 : k + 4])] for k in range(1, len(tokens), 4)
            ]
            if replay(puzzles[i], candidate) < len(programs[i]):
                output[i] = candidate
    return output
