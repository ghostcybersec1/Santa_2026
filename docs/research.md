# Santa 2026 • The Elf Calculator

**Team research and engineering playbook** · 18 December 2026 · [Kaggle competition](https://www.kaggle.com/competitions/santa-2026)

> **Build one reliable verifier and many ways to find shorter programs.** Keep the shortest verified program for each puzzle. Spend the next hour of compute where it is most likely to remove instructions from the combined submission.

**Latest production result** · The [tuned second search](../notebooks/02_model_selection.ipynb) and the original baseline combine to produce 163,847 instructions (`outputs/production/submission.csv`). See the [model comparison and release analysis](../README.md#what-the-ml-model-contributes) for the 72-trial study.

**Original standalone experiment** · The [first notebook](../notebooks/01_elf_calculator.ipynb) produced a baseline (`outputs/baseline/submission.csv`) covering all 1,000 scored puzzles in **165,879 instructions**. The run manifest (`outputs/baseline/metrics.json`) records the inputs and the exact score. The [setup guide](../README.md) explains how to rebuild it. The production entry was submitted separately and Kaggle confirmed 163,847 instructions on 18 December 2026.

**Evidence and scope.** The notebook uses the official puzzle descriptions and our own generated programs. It reads the sample only for a post-export comparison. The annotated research review covers 40 papers and preprints. Sections 1 and 2 report our measurements, section 3 isolates a mathematical question, and the remaining design proposals identify experiments beyond the current solver.

| Start here | Decision it supports |
|---|---|
| [1. Competition and score](#1-competition-and-score) | What must be correct, and how big is the gap? |
| [2. Research priorities](#2-research-priorities) | Where should the team invest first? |
| [3. A controlled experiment](#3-a-controlled-experiment) | When does searching for two new values pay? |
| [4. Architecture](#4-architecture) | What should be built, in what order, with what interfaces? |
| [5. Constructing short programs](#5-constructing-short-programs) | How do we build useful shared arithmetic from scratch? |
| [6. Improving an existing program](#6-improving-an-existing-program) | How do we replace a region and tell when it is exhausted? |
| [7. Scheduling and verification](#7-scheduling-and-verification) | Which shorter graphs can actually run? |
| [8. Experiments and compute](#8-experiments-and-compute) | How do we compare solvers and allocate time? |
| [9. Delivery and participation](#9-delivery-and-participation) | What should be ready by each deadline? |
| [10. Annotated publications](#10-annotated-publications) | Which papers inform each design decision? |
| [11. Reproduce the experiment](#11-reproduce-the-experiment) | How do we check the numbers without Kaggle data? |
| [12. Check a submission locally](#12-check-a-submission-locally) | How do we score a CSV with standard Python? |

## 1. Competition and score

Read the [overview](https://www.kaggle.com/competitions/santa-2026/overview), [calculator and files](https://www.kaggle.com/competitions/santa-2026/data), [evaluation](https://www.kaggle.com/competitions/santa-2026/overview/evaluation), [rules](https://www.kaggle.com/competitions/santa-2026/rules) and [timeline](https://www.kaggle.com/competitions/santa-2026/overview/timeline) before the first run. Those pages take precedence over this dated guide.

### The contract

| Item | What the implementation must do |
|---|---|
| Objective | Minimize the sum of instruction counts for all 1,000 scored puzzles. The full set determines the visible score. One invalid row rejects the entire submission. |
| State | Load the ordered `starting_values` into registers starting at 0. The rest of registers 0–47 are undefined. No implicit constants. |
| Operation | Each JSON instruction is `[op,i,j,d]`. Read two defined operands before writing the destination. Either source can be overwritten, and both sources may be identical. |
| Arithmetic | Use `+`, `-`, `*`, `/`. For subtraction require first operand greater than second. For division require zero remainder. Every written value must be in `[1, value_limit]`, with the row's limit at most `10^18`. |
| Coverage | Count targets present at initialization and after every write. A target stays covered after overwrite. Target order is free. An already covered target can help build another. |
| Limits | At most 4,096 operations and 131,072 UTF-8 bytes in each decoded CSV program field. All operations count, including duplicates and trailing operations. |
| File | UTF-8 CSV. Header `id,program` in that order. Exactly one row for each ID `scored_0001` through `scored_1000`. The second field encodes a JSON array. Use a CSV writer. |

The data bundle contains `puzzles.csv` with `id`, `starting_values`, `targets`, `value_limit` and `registers`, plus a valid `sample_submission.csv`. The 200 rows in `practice_puzzles.csv` also have `family`, `design_tier` and `lower_bound`. Practice overrepresents tiny cases. Use it to debug, learn which techniques work and calibrate small exact searches. Measure the final objective on the scored rows.

### Original standalone score

The objective is additive and deterministic. We can measure every change on the official puzzles without using a competing entry as an input. These totals come from the row-level ledger (`outputs/baseline/per_puzzle.csv`).

| Stage | Total instructions | What changed |
|---|---:|---|
| Official sample | 1,490,379 | Evaluated separately after export |
| Independent fallback | 1,463,413 | Binary prefixes plus exact search for tiny limits |
| Fixed pair | 191,022 | Two search policies selected on practice data |
| Learned pair | 190,391 | Same number of policy calls on non-tiny puzzles, saving 631 |
| Best of both pairs | 189,961 | More policy calls where the selections differ |
| Wider search and branch replacement | 170,556 | Removes 19,405 steps from the pooled result |
| Remove and share helpers | 166,143 | Removes another 4,413 |
| Recombine branches from our own attempts | **165,879** | Removes 264 across 188 puzzles |

The longest program has 350 instructions. The largest decoded JSON field is 5,034 bytes. The final file uses 88.87% fewer instructions than the official sample. This comparison measures improvement over the sample. It gives no rank or guarantee of optimality.

### The part of the score we control

Let `S` be the starting values, `T` the distinct targets and `m = |T ∖ S|`. Mark the first instruction that produces each missing target. Every legal complete program has exactly `m` such instructions. Everything else is overhead we can try to reduce.

```text
length = m + instructions that do not first cover a missing target
portfolio score = sum over puzzles of the shortest verified length available for that puzzle
```

The second equality follows because puzzles have no shared state or cross-row constraint on construction. If solver A produces lengths (100, 130) and B produces (110, 122), keep (100, 122). Combining at row level saves eight steps over the better standalone total. Mixing instructions inside a row requires a new proof of feasibility.

**A useful lower bound.** Sort the missing targets as `t₁ < … < tₘ`. Start with `U₀ = max(S)` for nonempty starts and compute `Uₖ₊₁ = min(limit, max(2Uₖ, Uₖ²))`. Let `d(t)` be the first index such that `U ≥ t`. Then

```text
LB = max( {m} ∪ { d(tᵢ) + m − i  for i = 1..m } )
```

No operation can outgrow this envelope in one step. None of the `m−i+1` targets at least as large as `tᵢ` can appear before step `d(tᵢ)`, and only one can first appear per step. The bound handles a start of 1 and returns 0 when all targets are present. Apply the same argument to remaining targets from a live search state. A program matching this bound is optimal. A large gap to it is weak evidence of opportunity. Never add the full growth and target counts blindly because a growth step can also hit a target.

## 2. Research priorities

### What our experiments tell us

**Learning problem.** One data point is a puzzle. The input comprises 22 numeric features of its starts, targets and limit. The label comprises the 12 measured policy lengths. All 2,400 attempts ran on the 200 practice puzzles. Of those, 2,397 yielded executable programs. A failed schedule receives the worst feasible cost on that row plus eight for training. We center the row before fitting 320 Extra Trees. During evaluation, only verified lengths count. A failed policy falls back to a verified alternative.

**Control.** Greedily choose a fixed pair using the training fold. Compare it with the two lowest predicted costs for each held-out puzzle. Each row appears in one test fold. The five-fold totals below are sums over the individual held-out decisions (`outputs/baseline/practice_oof.csv`). The family column is for diagnosis only. The practice comparison uses the native policies on tiny puzzles, too. Production uses exact search for those rows on both sides.

| Practice family | Fixed pair | Learned pair | Net saving |
|---|---:|---:|---:|
| Independent | 13,081 | 13,071 | 10 |
| Mixed | 11,530 | 11,456 | 74 |
| Multiplicative | 5,294 | 5,263 | 31 |
| Shared | 9,105 | 9,094 | 11 |
| Tiny | 61 | 60 | 1 |
| **Total** | **39,071** | **38,944** | **127** |

The scored comparison produced 247 wins, 648 ties and 105 losses for the learned pair. The net gain was 631 at equal policy count. Policies have different runtimes. We developed the policies using practice data, so these folds assess the selector within that solver family. The 24,082 steps saved after pooling came from additional arithmetic optimization.

**Decision about recombination.** Starting independently from 166,143, joining only known values saved 143. Adding four more model-ranked policies to that method saved 211 in total. Searching for two-step links between existing programs saved 264 in total, with no additional construction policies. The release uses this last variant. Those three gains overlap and must not be added.

**Next experiment.** Of 1,000 puzzles, 330 have a largest target above 50 bits. They account for 70,962 steps, including 61,034 above the count of missing targets. Freeze those rows, try cutting two linked branches together, and compare against independent restarts for the same CPU time. Measure scheduling losses, verified gains and steps removed per CPU-hour. A large overhead alone does not prove it can be removed.

### Five operating decisions

1. **Own the score locally.** A row enters the release set only after independent replay. No leaderboard query is needed to compare two valid local files.
2. **Optimize the cost of the union.** Charge a helper once when shared, count every recomputation and include setup. The shortest isolated expression can make the whole puzzle longer.
3. **Separate discovery from proof.** Use approximate estimates to decide what to explore. A failed heuristic search rules out nothing. An exact restricted proof has a named scope.
4. **Protect diversity.** Retain a small set of equal-length or slightly longer programs with different dependencies. Only the shortest validated one is eligible for automatic promotion.
5. **Record why attempts failed.** Distinguish no cheaper arithmetic, an incomplete search, an unscheduled graph and a replay failure. Each calls for a different fix.

## 3. A controlled experiment

**Question.** If no single new helper reduces cost, is it worth trying two together? We can answer exactly on small synthetic puzzles before paying for a large search.

Start with `{2,3}`, set the limit to 40 and take every pair of distinct targets in `10..40`, giving 465 puzzles. A *bank* is a set of numbers the solver may construct. Only 2 and 3 are available for free. Both targets are always permitted. Allow zero, one, two or arbitrarily many distinct helper values outside the bank and targets. Count every instruction.

| Allowed bank | No extras | ≤1 extra | ≤2 extras | Unrestricted | Puzzles where one did nothing but two helped |
|---|---:|---:|---:|---:|---:|
| A = {1, 2, 3, 4, 8, 16, 24, 32, 40} | 2,497 | 2,093 | 1,951 | 1,946 | 63 / 465 |
| B = A ∪ {5, 6, 7, 9} | 2,109 | 1,947 | 1,946 | 1,946 | 1 / 465 |

Totals are sums of exact minima under each restriction. An independent C++ search over individual target pairs agreed with the [Python experiment](#11-reproduce-the-experiment), including the counts of strict improvements. Both banks are deliberately small design choices. No competition data entered this experiment.

**Worked case.** With bank A and targets 20 and 31, the optimum is six instructions even when one extra value is allowed. A six-step construction forms 4, 16, 32, 1, 31 and 20. With two extra values, 9 and 11, four steps suffice.

| Step | Instruction | Calculation | Targets seen |
|---:|---|---|---|
| 1 | `["*",1,1,2]` | 3 × 3 = 9 | — |
| 2 | `["+",0,2,3]` | 2 + 9 = 11 | — |
| 3 | `["+",2,3,2]` | 9 + 11 = 20 | 20 |
| 4 | `["+",3,2,2]` | 11 + 20 = 31 | 20, 31 |

The final instruction overwrites 20 without losing credit. Since 9 is already permitted by bank B, adding just 11 suffices there.

**Decision.** Compare two uses of the same compute budget on real rows. One broadens the cheap values available to the constructor. The other proposes linked pairs chosen to replace a costly dependency. The drop from 63 to one shows how strongly the answer depends on the initial bank. These toy cases have no register pressure and cannot predict a Kaggle gain.

## 4. Architecture

The implemented system uses Python for verification, model fitting and job control, plus three C++17 programs for arithmetic search. The [self-contained notebook](../notebooks/01_elf_calculator.ipynb) embeds all sources, compiles them locally with OpenMP, and has no network dependency at runtime. The file layout and reproduction commands are in the [README](../README.md). CP-SAT, a persistent experiment database and the larger searches below are possible extensions.

```mermaid
flowchart TD
    P[200 practice puzzles] --> L[Run 12 policies and replay]
    L --> CV[Five-fold model and fixed-pair comparison]
    CV --> F[Fit selector on all practice rows]
    S[1000 scored puzzles] --> X[Extract 22 features]
    X --> M[Choose two policies]
    F --> M
    S --> B[Binary fallback or exact tiny search]
    M --> C[Construct and schedule candidate programs]
    F --> D[Fixed pair]
    D --> C
    B --> V[Python integer replay]
    C --> V
    V --> A[Best program and alternatives per puzzle]
    A --> H[Wider search and shared helpers]
    H --> R[Recombine with verified alternatives]
    R --> E[Replay and write the shortest legal program]
    E --> Q[Reopen CSV and check every row]
    Q --> T[Compare against official sample]
    Q --> Z[Independent standard-library audit]
```

### Proposed boundaries for a larger solver

| Module | Input → output | Invariant |
|---|---|---|
| `oracle/` | Raw puzzle + program → replay trace, coverage, length or error | Independent implementation with exact integers. No shared evaluator code with the fast search. |
| `profile/` | Puzzle + optional replay → features and problem groups | Only inputs available on scored rows can drive production routing. |
| `construct/` | Puzzle + budget + seed → several plans | Every constant has a construction or is a listed start. |
| `recipes/` | Allowed values → legal operand pairs for each result | Check the puzzle limit before admitting any result. Record alternatives even when their value matches. |
| `improve/` | Plan + selected region → candidate replacements, bound and status | Declare exactly which old values and outputs are fixed. |
| `schedule/` | Chosen dependencies → ordered instructions or a pressure trace | Every operand is live at its read. The count includes all recomputations. |
| `archive/` | Valid program + provenance → immutable record and current best | Atomic updates by puzzle and data version. A stale worker cannot replace a shorter row. |
| `runner/` | Frozen experiment plan → jobs, logs, checkpoints | Use deterministic seeds and expansion budgets for comparisons. Record elapsed and CPU time separately. |
| `release/` | Frozen list of 1,000 program hashes → CSV + verification report | Reopen the written bytes. Manifest sum, fresh replay and expected ID set must agree. |

### Keep three representations

1. **Recipe catalogue.** Map each integer `v` to alternatives `(a, op, b)` that evaluate to it. A recipe is a choice, so cycles may exist in the catalogue. A selected computation must be acyclic.
2. **Dependency graph.** Give each computation a unique node ID with its value, parents and target annotations. Each read points to one earlier definition. Repeated constructions of the same value may use separate nodes. This is a directed acyclic graph (DAG).
3. **Executable program.** A sequence of actual register reads and writes. Replaying it determines validity and score. Register numbers belong here. Introducing them during arithmetic discovery creates many equivalent search states.

To import a program, keep `register → latest definition` and resolve both reads before creating each new definition. Store the steps witnessing coverage of every target. For cleanup, pick a witness for each non-start target and retain its ancestors. Try different witnesses if a value occurs repeatedly. Recompile after any deletion or merge that changes dependencies.

**Archive design.** Keep one best executable row, up to eight diverse alternatives as an initial cap, and a separate queue of promising unscheduled graphs. Compare diversity by the Jaccard distance between non-start, non-target intermediate sets, with a secondary hash of operand choices. Collapse register renamings. Use a stable content hash for deterministic ties. If the best row is already submitted, preserve that exact artifact.

```text
Puzzle       = (id, ordered_starts, target_set, limit, registers, input_hash)
Job          = (puzzle_hash, parent_hashes, solver_version, parameters, seed, budget)
Candidate    = (recipe_hash, graph_hash, program_or_null, parent_hashes, source_rights)
Replay       = (valid, length, covered, first_hit_steps, peak_live, error_step, error_kind)
Run          = (job, status, cpu_seconds, wall_seconds, expansions, best_hash, proof_scope)
Release      = (input_hashes, ordered_program_hashes, code_revision, total, csv_sha256)
```

Store the program and graph bytes behind the hashes. An external reference needs an author, exact version, URL, license and upstream lineage. Hashes alone cannot reconstruct a submission.

## 5. Constructing short programs

### 5.1 Establish two safe starting points

**Official sample.** After exporting our programs, pass each sample row through the same independent interpreter for comparison. Keep the sample outside candidate generation, fallback selection and model training. Investigate any mismatch with official scoring before trusting further optimization results.

**Independent constructor.** Given any positive start `x`, derive 1 with `x/x` if needed. Keep 1 and grow each target by scanning the binary digits after the leading one. Double the prefix and add 1 for a set bit. Each prefix is positive and at most the target. Begin a new target from the register holding 1, doubling it into a separate slot on the first step. No copy instruction is needed. Skip already covered targets. This gives an arithmetic fallback with low register pressure. Our binary fallback passed replay and the instruction cap on every official puzzle.

Extend it to bases such as 3, 4, 8, 10, 16 and 32. Build only the base and digits actually needed. Compare nonnegative digits against balanced digits, which express a digit close to the base as a subtraction with carry. Test every intermediate when subtracting. For example, with limit 100, constructing 99 as `10 × 10 − 1` is legal if 10 and 1 are available. With limit 99 the same plan is illegal. A direct `9 × 11` still fits.

### 5.2 Turn the target list into a set of choices

For each target, generate several small plans using a common dictionary of affordable values. Retain alternatives by incremental operation count, overlap with other targets and estimated live ranges. Count the cost of making every operand.

| Pattern | Generation method | Guard against false savings |
|---|---|---|
| Direct reuse | Enumerate legal operations among starts, live values and previously covered targets. Allow squaring, doubling and self-division. | A value seen earlier might have been overwritten. Recover its actual producer or pay to rebuild it. |
| Shared quotient | For each base `b`, try `q = floor(t/b)` and `ceil(t/b)`. Group targets with matching quotients, bases or residuals. | Skip `q = 0`. Require `q*b ≤ limit`. For zero residual, emit the product alone. |
| Corrected products | For a reusable offset `r`, test whether `t−r` or `t+r` splits into available factors. Try small divisors, exact quotients and nearby squares first. | Use the actual construction cost of the residual. A frequently occurring large residual can beat many distinct small ones. |
| Differences | Index repeated target gaps and gaps between approximate products. If two targets share a difference, try making that difference once. | A target used as an operand must be generated early enough. Enforce an acyclic plan. |
| Multiple followed by division | For available `d > 1`, test whether `t*d` is already cheap. Then `(t*d)/d` can finish the target. | Discard `d > limit // t`. Do not exclude division globally on the basis of its frequency as a final operation. |
| Joint backward reduction | Replace a large outstanding number by smaller obligations built from other required numbers, quotients and remainders. Coalesce duplicate obligations across targets. | A smaller magnitude gives no guarantee of a shorter plan. Keep routes that temporarily rise above the target within the cap. |

**Example of shared setup.** Given starts 7 and 11, targets 76, 77 and 78 and a limit of 100, compute 77 by multiplication, 1 by self-division, then 76 and 78 by subtraction and addition. Four instructions finish all three. The middle target is also the shared intermediate. A constructor following sorted order can easily miss that role.

### 5.3 Search for structure across targets

A practical first implementation alternates a forward table of cheap values with backward requests for values that would finish several targets. The two sides meet on the **same integer**. A hash lookup proposes a plan. The full dependency union prices it.

For a desired result `t` and known positive operand `a`, the complete list of possible missing operands for one binary instruction is small.

| Desired relation | Proposed missing operand `x` | Required conditions in addition to the value cap |
|---|---|---|
| `x + a = t` | `t − a` | `t > a` |
| `x − a = t` | `t + a` | Sum fits |
| `a − x = t` | `a − t` | `a > t` |
| `x × a = t` | `t / a` | `t % a == 0` |
| `x / a = t` | `t × a` | Product fits |
| `a / x = t` | `a / t` | `a % t == 0` |

For a fixed pool of `n` values, build the one-step table in quadratic time, storing several sources for useful results. For each missing target, scan the pool once and probe for the inverse values above. This finds many two-instruction finishes. For three instructions, also test a final operation combining two newly built results, or a second backward layer. Enumerating a new result combined only with an old operand misses patterns such as `x*x` when `x` is new. Include square roots of exact squares, halves of even targets and self-division for 1. Keep exhaustive variants confined to small regions.

**Proposed experiment with shared factors.** Find pairs of targets that share an exact factor, then evaluate the number of extra operations needed to produce that factor and both cofactors. Compare the union of the plans with separate constructions. Repeat on magnitude-matched shuffled targets as a control. Require a real saving after register allocation and replay.

### 5.4 Make decisions globally

Use a beam search that keeps several partial plans at each round. A practical state contains selected recipes, unresolved values, covered targets, an estimate of live ranges and a pointer to its parent. Keep an executable-state variant for short suffixes.

```text
Start from the puzzle's initial values and uncovered targets.
Generate complete short finishes and partial plans for shared helpers.
For each plan, combine its dependencies with the existing graph.
Reject illegal operations, cyclic selections and proven budget violations.
Estimate remaining work across all unresolved targets.
Keep inexpensive states and reserve slots for different dependency patterns.
Periodically finish the best partial plans with a fast constructor.
Schedule, replay and archive every complete improvement.
```

A useful **ranking estimate** for adding a helper `h` to the available set `A` is

```text
benefit(h) = Σ over remaining t [estimated_cost(t | A) − estimated_cost(t | A ∪ {h})]
             − additional_cost_to_build(h | A) − pressure_penalty(h)
```

Estimate target costs from exact one- and two-step tables, then a cheap radix fallback. The sum can double-count savings when future plans overlap. Use it to order moves. Only a valid lower bound can justify discarding a branch as impossible. For the best moves, explicitly count the union of selected operations. Reserve some beam slots for pairs that look weak when tested separately.

### 5.5 Route work by observed structure

The [practice families](https://www.kaggle.com/competitions/santa-2026/data) are useful labels for diagnostics. The scored file omits them. Route using measurable features and let multiple methods compete when the signal is weak.

| Pattern to test | Measurable signal | First method | Countercheck |
|---|---|---|---|
| Tiny | Few starts and targets, small reachable set | Exact breadth-first or iterative-deepening search | Compare minima with the lower bound and heuristic output. |
| Shared | Repeated quotient, difference or inverse requests | Joint helper selection and shared prefixes | Charge the full setup, then remove each helper in turn. |
| Multiplicative | Many exact products or near-products with reused factors | Factor pairs, corrected products, shared squares | Compare with magnitude-matched random targets. |
| Independent | Few repeated relations | Several bases, dictionary search, residual optimization | Test whether weak local relations still share cheap constants globally. |
| Mixed | Strong patterns in a subset of targets | Build clusters separately, then join the dependency graphs | Compare with solving the whole row at once. |
| Tight upper limit | Many targets near `value_limit` | Prefer approaches from below and direct products | Near the cap, oversized products fail. Products exactly equal to a target remain legal. |

## 6. Improving an existing program

### 6.1 Start with cheap changes

Replay into a graph of definitions. Remove instructions after final coverage, then remove unused dependencies. Test merging repeated values, replacing a calculation with a cheaper available recipe and reordering independent operations. Always recheck liveness. Computing the same number twice can be the cheapest way to stay within 48 registers.

For each instruction, label which target witnesses depend on it by propagating target bitsets backward. Identify expensive branches used by only one target, shared nodes whose replacement would affect many targets, and long-lived values near the register peak. Immediate use counts alone miss nodes used once by a calculation that feeds many outputs.

### 6.2 Replace a region with a smaller program

Choose a connected set of operations, such as the predecessors of two to six targets, or calculations crossing a high-pressure interval. Define the boundary precisely.

- **Inputs** are values available from outside the region at entry or from retained producers. Charge any additional construction. Never treat an internal number as a free input.
- **Outputs** include every result required by surviving consumers and every target that would lose its only witness. Preserve any other register contents read by an unchanged suffix before its next write.
- **Budget** equals the number of instructions actually removed, less one for a strict improvement. Count extra work anywhere else in the program.

With a fixed instruction window, enforce the required registers at exit or rewrite later references consistently. With a graph replacement, reconnect every consumer, reject cycles and reschedule the full graph. A branch that appears to save three nodes in isolation might save none if another target still needs the deleted predecessors.

**First neighborhood portfolio**

| Move | How to generate it | When to use it |
|---|---|---|
| Short replacement | Enumerate one to three operations from the boundary and meet inverse requests. | Cheap first pass and tiny endgames. |
| Change a shared base | Replace one high-use base, then rebuild all dependent quotients and residuals together. | Rows with repeated coefficients or corrections. |
| Insert linked helpers | Generate `x` from cheap starts or surviving nodes, then `y` using `x`. Index which outputs can use either or both. Try to retire at least three old helpers for two new ones. | Individual introductions have stopped paying. Include pairs in which one helper only feeds the other. |
| Rebuild a larger branch | Remove a connected region around one costly shared predecessor. Try different bases and operation families from scratch. | The same small changes recur or the existing values are locally necessary. |
| Change the order | Keep all computations. Move ready nodes earlier or later and shorten live ranges. | A shorter graph misses feasibility by one or two registers. |

Allow some equal-length or slightly longer **working** states to escape a local minimum. Keep their budget separate and retain the previous best. Adapt the frequency of each move using verified gains per CPU-hour, with a minimum exploratory allocation. This is an application of adaptive large neighborhood search, discussed in [the reading list](#10-annotated-publications).

### 6.3 Check whether the current values can possibly improve

Let `V` contain the starts, targets and candidate results. Generate **every** legal recipe whose operands and result are in `V` for a claim about this full set. With unlimited storage, a value need be computed only once. Redirect every later use to its earliest construction. This relaxation can rule out gains even for the 48-register machine.

**Single-helper deletion in the notebook.** For each candidate helper, forbid it and mark the starting values as available. Repeatedly mark the output of every legal recipe whose operands are both available, skipping the forbidden output. Stop when no value changes. This order prevents circular recipes from supporting themselves. If all targets remain reachable, reconstruct the chosen derivations, trim unused nodes and try a register schedule. This is the role of `prune_once` in [elf_polish.cpp](../src/solver/elf_polish.cpp).

If the recipe catalogue is complete within a feasible pool and a value cannot be removed even with unlimited registers, it is mandatory in that pool. Counting mandatory non-start values gives a lower bound within the pool. Two individually removable values may still be impossible to delete together.

### 6.4 Use an exact solver selectively

Model selection of arithmetic in a finite catalogue with CP-SAT or a mixed-integer solver. For each value `v`, use a Boolean `x[v]` and an integer rank `r[v]` between zero and `|V|`. For each recipe `e = (a, op, b) → v`, use a Boolean `y[e]`. Omit recipes producing a start.

```text
x[s] = 1 and r[s] = 0                                   for each start
x[t] = 1                                                 for each target
sum(y[e] for e producing v) = x[v]                       for each non-start v
y[e] implies x[a] and x[b]                               for each recipe
y[e] implies r[v] > r[a] and r[v] > r[b]                for each recipe
sum(x[v] for non-start v) ≤ incumbent_length − 1         for a strict improvement test
```

Use integer IDs and prevalidated recipes. The constraint solver need not multiply large symbolic variables. Ranks ensure that chosen recipes have an evaluation order. Prune identical commutative alternatives, impossible producers and values unreachable from real inputs. Include the incumbent's recipes and test feasibility at its length before trying one less. For an optimization run, minimize the same sum and record the best bound.

| Result | What we learned | Next action |
|---|---|---|
| Feasible under the cap | A smaller arithmetic DAG exists. | Try several schedules, then verify the actual emitted programs. |
| Infeasible with all legal recipes in `V` | No shorter executable program restricted to `V` exists. | Change the allowed values. Record the exact pool hash. |
| Infeasible after heuristic recipe filtering | Only that filtered model is ruled out. | Add alternatives or relax the filters. |
| Timeout or unknown | No impossibility result. | Record the bound and status. Change the neighborhood or budget. |
| Invalid model | The experiment is broken. | Quarantine its results and repair the encoding. |

See the [official CP-SAT status definitions](https://developers.google.com/optimization/cp/cp_solver). A lower bound for a restricted catalogue need not lower-bound the unrestricted puzzle. A shorter solution with unbounded storage need not fit the real machine.

**Exact fallback for a small fixed DAG.** Search the sets of operations already scheduled. A state determines the values still needed by unscheduled operations. Try each ready operation whose result fits after its dying inputs are released. Memoize failed sets. With fixed producers, no recomputation, interchangeable registers and no externally pinned register addresses, the scheduled set is sufficient. For a small region include all live-through values. The state count can grow exponentially, so use it on difficult small regions and as a test oracle.

## 7. Scheduling and verification

### 7.1 Allocate on the last read

Maintain use counts for each definition. Among ready operations, first try those that retire many distinct operands, finish targets with no future uses or shorten long live ranges. Break ties several ways. Always try a destination belonging to a dying operand before demanding a new slot.

```text
required_now = live_before − distinct_operands_whose_last_read_is_here + 1
```

The result needs a physical destination even if it is immediately discarded after hitting a target. If both sources are the same register, consume both reads but release one slot. An unused starting value is overwritable. Target coverage and liveness are separate facts.

**Boundary test.** At 48 live values, an instruction with no dying operands needs a 49th slot. If one operand dies, its register can hold the result. When the sources are identical and that value dies, there is still only one released slot.

If a schedule fails, try alternate topological orders, defer cheap constants, change producers and swap nearby independent instructions. The current compiler tries five backward schedules after the original ordering fails. A future experiment could use the sum of live values above the 48-register limit to rank infeasible orders. Stop applying this penalty once an order is feasible.

Next, try dropping a long-lived cheap value and recomputing it. Charge every added instruction. There is no external memory or free copy. If a graph was one step shorter and needs one recomputation, retain it only as an alternative. A failed greedy schedule is inconclusive.

### 7.2 The independent referee

Parse the serialized file with a strict CSV reader and inspect each decoded field before JSON parsing. Require actual integer indices, excluding booleans and floats. Require the right header, field count, unique IDs, exact row set and limits. Validate the shape of the outer array and every instruction. Replay all instructions, even after coverage is complete.

```text
registers = ordered starts followed by undefined slots to a total of 48
missing = distinct targets minus starting values
for each instruction at step k:
    validate its shape, operator and three index types and ranges
    read a and b from the old register state, reject undefined reads
    evaluate with exact arithmetic, checking subtraction and division preconditions
    reject a result outside [1, limit]
    write the result to the destination and remove it from missing
reject if missing is nonempty
return length and trace
```

Python integers make a convenient reference. In the native engine use `a <= limit / b` with positive integer division before multiplying, or compute the product in a wide integer type. Two inputs up to `10^18` can produce a temporary product of `10^36`. For addition test `a <= limit - b`. Never round a division or parse puzzle integers through floating point.

| Regression case | Expected result |
|---|---|
| Starts already cover all targets, program `[]` | Accept with zero cost. |
| Starting register overwritten after witnessing a target | Keep credit. Reject a later read that assumes the old value. |
| `[7]` with `["/",0,0,0]` and target 1 | Accept. Both operands are 7 before the write. |
| `[3,5]` with targets 8 and 16, first write 8 over 3, then double 8 in place | Accept in two steps when the limit permits. |
| Equal subtraction, negative subtraction, 7 divided by 3, read of undefined register | Reject at the offending instruction. |
| Legal arithmetic equal to the limit, then a result one above it | Accept equality. Reject the overshoot even if a later step would undo it. |
| `10^18 × 10^18` under the maximum limit | Reject without overflow. |
| Covered row followed by a legal redundant instruction or an illegal one | Count the legal extra step. Reject the illegal row. |
| Indices −1, 48, `true`, `1.0` or a string, malformed JSON, extra CSV column | Reject. |
| 4,096 versus 4,097 legal steps, or 131,072 versus 131,073 decoded bytes | Accept the boundary when all other conditions hold. Reject the excess. |
| Duplicate ID with the right total row count, or a practice ID replacing a scored ID | Reject the file. |

Generate random legal programs, mutate one field at a time and compare the native and reference traces step by step. Log the input hash, index, source values, operator, destination and violated rule. Also test register renaming that preserves initial assignments, commutative source swaps and removal of a dead suffix. Keep the smallest case of each disagreement.

## 8. Experiments and compute

### Measure the marginal contribution of each solver

Freeze a set of verified best rows before comparing methods. For a candidate length `C[p]` and frozen length `B[p]`, count `gain[p] = max(0, B[p] − C[p])`. Treat a failed or missing candidate as zero gain and count its failure separately. Include all compute spent on misses.

| Metric | Why it matters |
|---|---|
| Sum of verified gains, number of winning rows, largest gain | Distinguishes broad improvements from a few unusual wins. |
| Gain per CPU-hour and elapsed time to first gain | Determines which search deserves another budget allocation. For accelerators, report device-hours and cost separately. |
| Contribution after removing one solver from the portfolio | Exposes overlap. Two strong standalone methods can produce nearly identical results. |
| Change in first-hit overhead per target, split by target count and headroom | Shows whether a gain comes from shared computation. Handle zero missing targets separately. |
| Distinct helpers introduced and old operations removed | Identifies useful structural changes. Track whole-program length alongside these diagnostics. |
| DAG savings lost during scheduling, peak pressure, failed repairs | Separates a weakness in arithmetic discovery from one in compilation. |
| Exact model size, solve status, bound and timeouts | Prevents interpreting timeouts or a small search space as evidence of global optimality. |

### First experiments in priority order

| ID | Paired comparison | Where to run it | Decision rule |
|---|---|---|---|
| E0 | Independent interpreter versus sample and native replay | All rows, synthetic boundary cases and random mutations | Fix every disagreement before ranking methods. |
| E1 | Binary construction versus multi-base and balanced digits | Practice, then all scored rows | Retain valid row-level wins and measure setup cost. |
| E2 | Greedy one-target finishing versus joint helper selection | Same starts, budgets and seeds, split by target count | Scale if joint planning adds unique validated gains. |
| E3 | Expand the cheap bank versus search for linked pairs versus both | Same frozen incumbents, especially rows with no single-helper gain | Run as a two-by-two test with a common control. Equalize CPU time across all four cells. |
| E4 | Fixed-pool simplification versus rebuilding small and large regions | Rows with a tight mandatory count plus a sample with slack | Stop fixed-pool attempts where infeasibility is proved. Evaluate new-value search separately. |
| E5 | Original ordering versus backward scheduling | Saved DAGs peaking at 49–52 under the first schedule | Hold scheduling time fixed. Count rescued programs and net savings after replay. |
| E6 | Single long search versus several shorter diverse restarts | Rows that show a wide spread between seeds | Compare total gains at the same aggregate CPU budget. |
| E7 | Hand-written proposal order versus learned ranking | Only after collecting successful and failed repairs | Include training and inference cost. Promote only on new, replayed savings on unseen puzzle IDs. |

**Comparison protocol.** Use all 200 practice puzzles for correctness. For a first engineering comparison, choose 100 scored rows stratified by target count, size, headroom and current length. Freeze a second disjoint set of 100 for replication. Store exact IDs and seeds. Use the same frozen inputs and three or more matched seeds for stochastic comparisons. Compare totals per seed and the combined best rows for equal total work. Do not compare a best-of-ten run with a single run.

The evaluation has no hidden split. These internal panels protect engineering decisions against repeated tuning on favorite examples. They do not restrict which puzzles can be optimized. Run promising methods over all 1,000. Once the new baseline is frozen, remeasure marginal gains because they often shrink.

**Build a recovery benchmark.** When a row improves, save the earlier program and the new length. Hide the improved program from the next trial. Ask each solver to recover that length from the earlier version under a fixed budget. Add synthetic rows built by known legal programs and perturb their target lists. A known construction is an upper bound unless minimality is proved.

### Operating budget

- Begin with a short, uniform sweep. At 30 CPU-seconds per row, one sweep costs 8.33 CPU-hours. On eight fully utilized cores that is about 63 minutes before overhead. Multiply by seeds and configurations when budgeting.
- As an initial policy, reserve 60% of the next budget for methods with recent verified gains, 25% for structurally different constructors and 15% for promising register repairs. Change these fractions when evidence changes. Return unused repair time to discovery.
- Estimate value by puzzle group and solver using recent saved instructions divided by total CPU time, including failures. Give untested groups a small trial. Avoid starving them after an unlucky first run. Reassess after each wave.
- Run independent puzzle jobs in parallel. Cap native and CP-SAT worker counts so processes do not compete for the same cores. Use fixed expansion counts for reproducibility and wall-clock caps for operations.
- Deduplicate jobs by inputs, parent, code revision, parameters and seed. Snapshot progress. If two workers improve the same row, merge through a transaction that rechecks the current best. Never sum overlapping wins twice.

**Example decision.** A method saves 90 instructions in ten CPU-hours. Another saves 75 in five hours but only 12 of those survive after adding the first method. The second method's marginal rate on the updated portfolio is 2.4 steps per CPU-hour. Compare the next investment against that rate, and repeat in the opposite order to see whether the first method is still worthwhile.

## 9. Delivery and participation

### Proposed calendar from 18 December 2026

| Dates | Work product | Exit test |
|---|---|---|
| Dec 18–20 | Entry logistics, protected data directory, reference verifier, sample replay, first independent constructor | All 1,000 rows pass after writing and reopening a CSV. Compute the local total twice. |
| Dec 21–26 | Multi-base constructor, inverse lookup, graph import, basic scheduler and archive | Every winning row has a reproducible parent, seed, code version and replay. |
| Dec 27–Jan 3 | Joint beam search, corrected products, shared differences and E3 | Select at least two complementary search methods using matched budgets. Record negative results. |
| Jan 4–10 | Mandatory-value test, bounded CP-SAT, larger replacements and pressure repair | Demonstrate a restricted proof on a known case. Measure gains and losses at scheduling. |
| Jan 11–17 | Full runs, recovery benchmark, new constructions for stalled groups | Rebuild the current release in a clean environment. Compare total and hashes. |
| Jan 18–21 | Confirm team and eligibility, audit provenance, prioritize remaining gains | Finish entry and any merger before the official cutoff. Maintain a valid accepted fallback. |
| Jan 22–26 | Focused jobs and final ablations, prepare the write-up | Freeze a reproducible candidate. Resolve any local versus Kaggle discrepancy. |
| Jan 27–28 | Final selection and contingency time | Verify accepted submissions and recorded score. Leave time for a corrected file. |

### Rules that affect engineering

- **Entry and team mergers close 21 January 2027 at 23:59 UTC. Final submissions close 28 January 2027 at 23:59 UTC.** Both correspond to 18:59 in New York on those dates. Confirm changes on the [official timeline](https://www.kaggle.com/competitions/santa-2026/overview/timeline). Complete account verification and rule acceptance early.
- The [competition rules](https://www.kaggle.com/competitions/santa-2026/rules) allow up to five people per team, 100 entries per day and two final selections. Use one account per participant. For a merger, check the combined submission count against the daily cap multiplied by competition days elapsed at the time of the request. Keep competition data and private code within the authorized team.
- Maintain a source and license inventory for dependencies. Keep the search independent. The current release uses the official files, our own program generators and locally generated training outcomes.

- Review sections B.4–B.7 and C.5–C.7, C.14 for data protection, external tools, sharing, rights and winner obligations. Keep raw data, logs containing puzzle content and licensed artifacts out of public repositories. The proposed team practice is to use synthetic examples when asking outside services for help.
- The [prize page](https://www.kaggle.com/competitions/santa-2026/overview/prizes) describes four placement awards and a separate Rudolph award for time in first place. If competitive for first, submit a verified improvement promptly. Keep a decision log from day one. Prize winners owe a detailed forum explanation within 14 days of close.
- Plan for delivery of the generating software and its documentation, including environment, resource needs, inputs, exact settings and search history. The rules specify CC BY 4.0 or Apache 2.0 for winning submissions and generating source, subject to their stated exceptions. See [Kaggle's documentation guidelines](https://www.kaggle.com/WinningModelDocumentationGuidelines). Keep executable search code, configuration and parent checkpoints alongside deterministic final assembly.

### Release checklist

- [ ] Verify the data version, rule acceptance, team membership, rights and attribution for every selected artifact.
- [x] Select the shortest eligible, validated program per ID. Freeze inputs and exact row hashes.
- [x] Write compact JSON into a UTF-8 CSV. Reopen it in a fresh process with the independent verifier.
- [x] Verify the header, exact ID set, field widths, all arithmetic, all targets and the sum of lengths.
- [ ] Record the CSV hash, expected score and run manifest. Compare against the last accepted file by puzzle.
- [x] Verify acceptance and score. Kaggle submission 60076861 matched the 163,847-step local audit.
- [ ] Confirm the final selection on Kaggle. Preserve the previous known-good file, reproduction instructions and a concise description of each original contribution.

## 10. Annotated publications

**Read these five first.** For joint construction, start with **13**. For bidirectional search, read **21**. For changing whole regions, read **35**. For registers, read **31**. For choosing an exact model, read **16**. Pair them with our measurements in [section 2](#2-research-priorities).

This is a targeted review of 40 papers and preprints. It covers integer construction, shared circuits, search, scheduling and compute allocation. Selection favors methods we can test in the remaining competition window. Dates refer to the publication or linked preprint. The right column gives proposed applications and limits. Claims about other instruction sets, complexity classes and speedups do not automatically carry over to this calculator.

### Integer construction and arithmetic games

| # | Publication | What to take into the solver |
|---|---|---|
| 01 | de Melo & Svaiter (1996), [The Cost of Computing Integers](https://doi.org/10.1090/S0002-9939-96-03173-5) | Formulate cost as operations on reusable intermediate integers. Their single-output starting conditions differ from ours. |
| 02 | Markström (2015), [The Straight Line Complexity of Small Factorials and Primorials](https://math.colgate.edu/~integers/p6/p6.pdf) | Study exhaustive generation of short arithmetic programs. Build a small exact oracle and compare how many states each pruning rule removes. |
| 03 | Saranurak & Jindal (2012), [Subtraction Makes Computing Integers Faster](https://arxiv.org/abs/1212.2549) | Motivate the signed-residual ablation. Some constructions benefit from subtraction. Enforce positive, bounded intermediates here. |
| 04 | Yao (1976), [On the Evaluation of Powers](https://doi.org/10.1137/0205008) | Use shared precomputation across multiple goals. Translate exponent addition into candidate integer chains and reprice every step. |
| 05 | Downey, Leong & Sethi (1981), [Computing Sequences with Addition Chains](https://doi.org/10.1137/0210047) | Treat the target set jointly. Their complexity result applies to a specific addition-chain problem and does not by itself classify Santa. |
| 06 | Bos & Coster (1989), [Addition Chain Heuristics](https://ir.cwi.nl/pub/5809) | Reduce a set of outstanding numbers backward. Compare several ways to replace its largest member, then reconstruct the forward plan. |
| 07 | Bergeron, Berstel, Brlek & Duboc (1989), [Addition Chains Using Continued Fractions](https://doi.org/10.1016/0196-6774(89)90036-9) | Try quotient and remainder chains for pairs of related targets. Benchmark against a fixed-base split. |
| 08 | Thurber & Clift (2021), [Addition Chains, Vector Chains, and Efficient Computation](https://doi.org/10.1016/j.disc.2020.112200) | Study depth-first pruning by remaining growth. Re-derive every bound for multiplication and subtraction before using it. |
| 09 | Hutton (2002), [The Countdown Problem](https://people.cs.nott.ac.uk/pszgmh/countdown.pdf) | Generate and evaluate expressions together. Reject illegal operations early. Countdown consumes inputs, while Santa allows reuse. |
| 10 | Alliot (2015), [The (Final) Countdown](https://arxiv.org/abs/1502.05450) | Compare arithmetic enumeration strategies and duplicate suppression in the short-window solver. Include coverage and availability in state comparisons. |
| 11 | Alcock et al. (2020), [Arithmetic Expression Construction](https://arxiv.org/abs/2011.11767) | Separate choices of expression shape, operators and leaf assignment. Try fixing one of these when exhaustive repair becomes too large. |

### Shared computations and exact synthesis

| # | Publication | What to take into the solver |
|---|---|---|
| 12 | Potkonjak, Srivastava & Chandrakasan (1996), [Multiple Constant Multiplications](https://web.cs.ucla.edu/~miodrag/papers/Potkonjak_TCAD_96.pdf) | Search for repeated subexpressions across outputs and test pairwise matching. Charge the actual arithmetic required for each shared term. |
| 13 | Voronenko & Püschel (2007), [Multiplierless Multiple Constant Multiplication](https://spiral.ece.cmu.edu/pub-spiral/pubfile/synth_28.pdf) | Use cumulative benefit over all targets to choose the next helper. Replace free hardware shifts with paid operations and allow general products. |
| 14 | Aksoy, Güneş & Flores (2010), [Search Algorithms for the Multiple Constant Multiplications Problem](https://doi.org/10.1016/j.micpro.2009.10.001) | Combine heuristic incumbents with exact bounded search. Use small replacement regions for the first transfer. |
| 15 | Garcia & Volkova (2022), [Towards the Multiple Constant Multiplication at Minimal Hardware Cost](https://arxiv.org/abs/2210.02742) | Compare alternative graph encodings and objective choices. Replace hardware area with emitted instruction count. |
| 16 | Haaswijk et al. (2020), [SAT-Based Exact Synthesis](https://doi.org/10.1109/TCAD.2019.2897703) | Split small repairs by DAG shape, break operand symmetries and distribute independent shape families. Their gates implement Boolean functions. |
| 17 | Perron, Didier & Gay (2023), [The CP-SAT-LP Solver](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.CP.2023.3) | Understand the solver behind the finite-recipe model. Compare an incumbent-minus-one feasibility query with full minimization. |

### Superoptimization and program synthesis

| # | Publication | What to take into the solver |
|---|---|---|
| 18 | Massalin (1987), [Superoptimizer — A Look at the Smallest Program](https://doi.org/10.1145/36177.36194) | Enumerate tiny instruction sequences shortest first. The fixed numeric inputs make exact local evaluation inexpensive. |
| 19 | Bansal & Aiken (2006), [Automatic Generation of Peephole Superoptimizers](https://theory.stanford.edu/~sbansal/pubs/asplos06.pdf) | Cache short replacements with explicit preconditions. Include live inputs, required outputs and cap in the cache key. |
| 20 | Schkufza, Sharma & Aiken (2013), [Stochastic Superoptimization](https://arxiv.org/abs/1211.0557) | Allow temporary regressions in a working candidate. Measure whether this escapes plateaus more often than strict improvement alone. |
| 21 | Phothilimthana et al. (2016), [Scaling Up Superoptimization](https://thakur.cs.ucdavis.edu/assets/pubs/mangpo_thakur_ASPLOS16.pdf) | Combine forward enumeration and inverse requirements. Let different search methods exchange smaller verified regions. |
| 22 | Bornholt et al. (2016), [Optimizing Synthesis with Metasketches](https://homes.cs.washington.edu/~djg/papers/popl16.pdf) | Organize the search into templates such as two products and one difference. Share the best known cost across templates. |
| 23 | Mell, Zdancewic & Bastani (POPL 2024), [Optimal Program Synthesis via Abstract Interpretation](https://arxiv.org/abs/2602.14717) | Explore sound interval bounds to discard impossible families. Division needs separate divisibility checks. |
| 24 | Meyer & Tepe (2026), [Oriented Metrics for Bottom-Up Enumerative Synthesis](https://doi.org/10.1145/3776717) | Investigate directional estimates of how easily one value can produce another. Their string and bit-vector metrics require a new arithmetic analogue. |

### Choosing a graph among equivalent expressions

For known integers, grouping recipes by their evaluated result already captures many useful equivalences. Start there. Adopt a general equality-saturation system only if a measured bottleneck justifies its maintenance cost.

| # | Publication | What to take into the solver |
|---|---|---|
| 25 | Willsey et al. (2021), [egg — Fast and Extensible Equality Saturation](https://arxiv.org/abs/2004.03082) | Retain alternative derivations instead of committing to the first rewrite. Validate all newly exposed intermediate results. |
| 26 | Yang et al. (2021), [Equality Saturation for Tensor Graph Superoptimization](https://arxiv.org/abs/2101.01332) | Price a shared subgraph once when selecting among representations. Test against a tree-based local cost model. |
| 27 | Sun, Zhang & Ni (2024), [E-Graphs as Circuits, and Optimal Extraction via Treewidth](https://arxiv.org/abs/2408.17042) | Look for narrow dependencies that make exact selection practical. Start with weakly connected subproblems. |
| 28 | Yin et al. (2025), [e-boost](https://arxiv.org/abs/2508.13020) | Seed an exact solver from a heuristic, prune and solve a smaller model. Keep the restricted proof scope visible. |
| 29 | Flatt et al. (2026 preprint), [Efficient Extraction for Effectful E-Graphs](https://arxiv.org/abs/2609.31887) | Study ordering constraints if jointly optimizing arithmetic and register writes. Compare with keeping those stages separate. |

### Registers, memory and recomputation

| # | Publication | What to take into the solver |
|---|---|---|
| 30 | Sethi & Ullman (1970), [The Generation of Optimal Code for Arithmetic Expressions](https://doi.org/10.1145/321607.321620) | Order independent expression trees by register demand. Shared DAGs require additional reasoning. |
| 31 | Kessler (1998), [Scheduling Expression DAGs for Minimal Register Need](https://doi.org/10.1016/S0096-0551(98)00002-2) | Use dynamic programming over partial schedules on small pressure-critical DAGs. Include the calculator's last-read overwrite rule. |
| 32 | Jin et al. (2023 preprint), [New Tools for Peak Memory Scheduling](https://arxiv.org/abs/2312.13526) | Model a computation with no recomputation as one-shot pebbling. Compare peak memory across schedules using unit-size values. |
| 33 | Jain et al. (2019 preprint), [Checkmate](https://arxiv.org/abs/1910.02653) | Decide when discarding and recomputing a value is cheaper than keeping it live. Replace tensor sizes with single registers. |
| 34 | Fradet, Girault & Honorat (2025), [Graph Transformations for Memory Peak Minimization by Scheduling](https://doi.org/10.1145/3707206) | Explore contracting simple subgraphs before exact scheduling. Confirm that a contraction preserves live-through values and legal overwrites. |

### Local search, resource allocation and learning

| # | Publication | What to take into the solver |
|---|---|---|
| 35 | Ropke & Pisinger (2006), [An Adaptive Large Neighborhood Search Heuristic for the Pickup and Delivery Problem with Time Windows](https://doi.org/10.1287/trsc.1050.0135) | Adapt the mix of removal and repair operators to recent results. Here an operator earns credit from verified instruction savings. |
| 36 | Fischetti & Lodi (2003), [Local Branching](https://doi.org/10.1007/s10107-003-0395-5) | Bound how many recipe-selection decisions can change around an incumbent. Expand the radius when small neighborhoods are exhausted. |
| 37 | Xu et al. (2008), [SATzilla](https://arxiv.org/abs/1111.2249) | Route puzzles using features and empirical performance. Change the prediction target to marginal score gain per unit of work. |
| 38 | Luby, Sinclair & Zuckerman (1993), [Optimal Speedup of Las Vegas Algorithms](https://www.cs.utexas.edu/~diz/pubs/speedup.pdf) | Benchmark varied restart lengths. Their guarantees for randomized completion time do not imply optimality for this changing score objective. |
| 39 | Odena et al. (2020 preprint), [BUSTLE](https://arxiv.org/abs/2007.14381) | Rank intermediate values using features of actual executions. Collect failed candidates as well as winning traces. |
| 40 | Shi et al. (2022), [CrossBeam](https://arxiv.org/abs/2203.10452) | Learn which operands to combine during bottom-up search. Match the hand-designed beam's compute budget and verify all completions. |

### Where the research enters this implementation

| Idea | Implementation | Limit of the transfer |
|---|---|---|
| Shared arithmetic for several targets | [Dictionary and graph constructor](../src/solver/elf_search.cpp) | A graph still needs a physical register schedule |
| Feature-driven algorithm selection | [Training and comparison](../src/solver/engine.py) | Two chosen policies can overlap and runtimes can differ |
| Local program synthesis | [Pruning and shared helpers](../src/solver/elf_polish.cpp) | Bounded search may miss valid alternatives |
| Alternative expressions for one integer | [Recombination](../src/solver/elf_merge.cpp) | Tree costs can overcount shared inputs. Replay decides whether a replacement improves the score |
| Independent semantics | [Standalone audit](../tools/verify_submission.py) | Local replay cannot establish Kaggle acceptance |

## 11. Reproduce the experiment

Run the following block with standard Python 3. It has no external dependencies. The fourth result column is unrestricted. The code searches all target pairs together, once per bank.

A state is a set of available integers. The search retains only operations that add a new integer. Keeping all previous values is safe here because there are only 40 possible values and 48 registers. Repeating a value cannot improve the shortest unrestricted-storage construction. Breadth-first expansion therefore finds the minimum length for every pair and allowance.

Once unrestricted cases are solved, any state with more than `k + 2` values outside the bank cannot help a remaining allowance of `k`. At most two of those values can be the targets. The ten-step cutoff is a safety check. The assertion requires every answer to have been found.

```python
from itertools import combinations, combinations_with_replacement as pairs


def experiment(bank):
    best = {g: [None] * 4 for g in combinations(range(10, 41), 2)}
    level = {frozenset({2, 3})}
    for depth in range(1, 11):
        needed = max(i for v in best.values() for i, x in enumerate(v)
                     if x is None)
        nxt = set()
        for s in level:
            out = set()
            for a, b in pairs(sorted(s), 2):
                out.update((a + b, b - a, a * b))
                if b % a == 0:
                    out.add(b // a)
            for x in out - s:
                if 1 <= x <= 40:
                    t = s | {x}
                    if needed == 3 or len(t - bank) <= needed + 2:
                        nxt.add(t)
        level = nxt
        for s in level:
            for g in combinations(sorted(x for x in s if x >= 10), 2):
                first = min(3, len(s - bank - set(g)))
                for k in range(first, 4):
                    if best[g][k] is None:
                        best[g][k] = depth
        if all(None not in v for v in best.values()):
            break

    assert all(None not in v for v in best.values())
    totals = [sum(c) for c in zip(*best.values())]
    wins = [sum(v[i] < v[i-1] for v in best.values()) for i in (1, 2, 3)]
    joint_only = sum(a == b > c for a, b, c, _ in best.values())
    return totals, wins, joint_only, best[20, 31]


bank_a = {1, 2, 3, 4, 8, 16, 24, 32, 40}
bank_b = bank_a | {5, 6, 7, 9}
for bank in (bank_a, bank_b):
    print(experiment(bank))
```

Expected output in order of total lengths, numbers of strict wins over the preceding allowance, cases requiring a pair for the first saving, and lengths for targets 20 and 31.

```text
([2497, 2093, 1951, 1946], [267, 129, 5], 63, [6, 6, 4, 4])
([2109, 1947, 1946, 1946], [133, 1, 0], 1, [6, 4, 4, 4])
```

**Next controlled comparison of helper strategies.** Freeze the current independently generated programs. Run E3 on identical scored puzzles under equal budgets. For each newly shortened row, save the old graph, new graph, overwritten registers, first-hit steps and net saving. That evidence determines whether the next week should go to candidate generation, joint search or scheduling.

## 12. Check a submission locally

In this repository, run `python3 tools/verify_submission.py` from the root. The standalone version below can also be used elsewhere. After joining and downloading the [official data](https://www.kaggle.com/competitions/santa-2026/data), run this entire block in Bash from the directory containing the extracted files. Change the second filename to check a candidate. The command requires only Python 3 and writes no files. It expects the official scored puzzle schema. It stops at the first error and prints a local total only after every ID passes.

```bash
python3 - puzzles.csv sample_submission.csv <<'PY'
import csv
import json
import sys

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def replay(puzzle, cell):
    require(len(cell.encode("utf-8")) <= 131072, "oversized program field")
    program = json.loads(cell)
    require(type(program) is list and len(program) <= 4096, "program shape or length")
    start = json.loads(puzzle["starting_values"])
    cap = int(puzzle["value_limit"])
    require(int(puzzle["registers"]) == 48 and len(start) <= 48, "puzzle schema")
    regs = start + [None] * (48 - len(start))
    missing = set(json.loads(puzzle["targets"])) - set(start)
    for k, ins in enumerate(program, 1):
        require(type(ins) is list and len(ins) == 4, f"step {k} shape")
        op, i, j, d = ins
        require(all(type(n) is int and 0 <= n < 48 for n in (i, j, d)),
                f"step {k} register index")
        a, b = regs[i], regs[j]
        require(a is not None and b is not None, f"step {k} undefined source")
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/" and a % b == 0:
            v = a // b
        else:
            raise ValueError(f"step {k} unknown operator or inexact division")
        require(1 <= v <= cap, f"step {k} result out of range")
        regs[d] = v
        missing.discard(v)
    require(not missing, f"missing targets {sorted(missing)}")
    return len(program)

expected = {f"scored_{i:04d}" for i in range(1, 1001)}
csv.field_size_limit(131072)
with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f, strict=True))
puzzles = {p["id"]: p for p in rows}
require(len(rows) == 1000 and set(puzzles) == expected, "check puzzles.csv IDs")
lengths = {}
with open(sys.argv[2], encoding="utf-8", newline="") as f:
    reader = csv.reader(f, strict=True)
    require(next(reader, None) == ["id", "program"], "invalid header")
    for row in reader:
        require(len(row) == 2, f"CSV line {reader.line_num} field count")
        key, cell = row
        require(key in expected and key not in lengths, f"unknown or duplicate {key}")
        try:
            lengths[key] = replay(puzzles[key], cell)
        except (ValueError, RecursionError) as error:
            raise ValueError(f"{key} {error}") from error
require(set(lengths) == expected, f"missing IDs {sorted(expected - set(lengths))[:5]}")
print(f"Verified {len(lengths)} rows, total {sum(lengths.values()):,}, "
      f"longest {max(lengths.values()):,}")
PY
```

The checker passed synthetic 1,000-row CSV tests, the official worked example and boundary tests for arithmetic, indices, program length and cell size. It assumes trusted official puzzle inputs. This block also verified the 1,000 official rows in the standalone baseline, totaling 165,879 instructions. It is intentionally strict about the CSV format. It does not submit files, assess provenance or replace confirmation from Kaggle.
