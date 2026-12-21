# Grid Pathfinding — A\*, Theta\*, JPS, ACO

> **Advanced Algorithms · Topic 4** — *Metaheuristics (ACO/GA/PSO) vs heuristic search*
> Benchmark on MovingAI grids · Python 3.10+ (stdlib only)

This document is the **single source of truth** for the project: problem model, dataset, code architecture, algorithm specifications, experimental protocol and the 6-8 week roadmap. If code and documentation disagree, fix one of them in the same PR.

---

## 0. Project status (TL;DR)

| Item | Status |
|---|---|
| Problem model, movement model, corner-cutting policy | Done |
| MovingAI data loading (`.map` / `.scen`) with validation | Done |
| Package, CLI, benchmark runner, metrics | Done |
| **A\*, Theta\*, JPS, ACO (core search)** | **Done** (A\*/JPS match the `.scen` optimum on 70/70 scenarios) |
| Informed ACO extension | Done (`InformedAntColony`, not in `ALGORITHMS`) |
| Unit tests | 145 tests (all active, including the full 70-scenario optimality checks) |
| Experiment scripts (JPS, ACO, density, memory) | Done |
| Full benchmark results, figures, report, video | Main benchmark + additional experiments + SVG figures done (`results/`, `docs/`, `docs/figures/`); report, video pending |

Quick check:

```bash
PYTHONPATH=src python -m pathfinding.cli verify --data-dir Data   # pass
python -m unittest discover -s tests -t . -v                      # pass
```

---

## 1. Context and goals

Course project for **Advanced Algorithms** (MSc in Computer Science), teams of 4-5 students, 6-8 weeks. The team chose **Topic 4**: a critical comparison between **metaheuristics** (ACO/GA/PSO) and **heuristic search** (A\*, Theta\*, JPS) on a standard path planning benchmark.

**Minimum requirements for Topic 4 (mandatory):**

1. Implement **A\*** (8-connected, octile heuristic), **Theta\*** and **at least one metaheuristic (ACO or GA)** on MovingAI grids, covering **at least 2 map families**.
2. Report: path length, **optimality gap versus A\***, runtime, number of expanded nodes / number of evaluations; run the metaheuristic **at least 30 times per scenario**.
3. Algorithm analysis: admissibility and consistency of A\* (each node expanded at most once), `O(|E| log |V|)` complexity; a **counterexample where Theta\* is not optimal**; per-iteration complexity of the metaheuristic; the **meaning of ACO convergence** and the **No Free Lunch theorem**.
4. Critical comparison against **A\*, Theta\*, JPS**.

**Suggested extensions (optional, +1 point):** 3D UAV on DEM with a composite objective (reproducing SPSO); **hybridising ACO with the A\* heuristic**; design ablation; log-log analysis.

**Deliverables:** PDF report, 20-25 minute video (at least 4 minutes per member), source code plus a README that reproduces the results. Submission deadline is **no later than 2 days before the final exam**; late submissions lose 10% per day.

**Why Python:** the assignment allows Python 3.10+ or C++; the team chose Python to focus on algorithm analysis and fast experimentation. All code uses **only the standard library** (`heapq`, `unittest`), so there is no dependency-version risk. If runtime across languages is compared, state it explicitly in the report and add language-independent quantities (expanded nodes, collision checks).

---

## 2. Problem

### 2.1. Input

- **Grid map** `G` of size `W × H`, where each cell is *free* or *obstacle*.
- **Start** `s` and **goal** `g`, both free cells.
- 8-direction movement, orthogonal cost `1`, diagonal cost `√2`, **no corner cutting**.

### 2.2. Output

A path `P = [p₀, p₁, …, pₙ]` with `p₀ = s`, `pₙ = g`, every `pᵢ` free, and every step `(pᵢ, pᵢ₊₁)` legal. If no path exists, return **failure** (do not raise an exception).

For Theta\*, consecutive waypoints do not have to be 8-neighbours: they only need **line of sight** and must not cut through an obstacle.

### 2.3. Objective

```
P* = argmin_P L(P),     L(P) = Σ c(pᵢ, pᵢ₊₁)
```

- A\* / JPS: optimal in the **grid search space** (discrete cell-to-cell paths).
- Theta\*: *approximate* optimisation in the **any-angle space**; no global optimality guarantee, so report the **optimality gap** and never claim "optimal".
- ACO: approximate solutions, evaluated by gap + success rate + variance across seeds.

### 2.4. Difficulty

- Single-goal grid pathfinding: polynomial (`O(V log V)` with A\*).
- Optimal any-angle planning: related to visibility graphs, theoretically harder as constraints grow.
- ACO for shortest path: no optimality guarantee; cost per iteration is `O(n_ants × L)` where `L` is the path length.
- **No Free Lunch:** no metaheuristic dominates every problem class, so conclusions must be drawn *per map family*, not globally.

---

## 3. Movement model (mandatory and shared by all algorithms)

### 3.1. Connectivity and cost

| Movement | Cost |
|---|---:|
| Horizontal / vertical | `1` |
| Diagonal | `√2` |

`L(P) = Σ c(pᵢ, pᵢ₊₁)`.

### 3.2. Corner cutting — **forbidden**

A diagonal step `(dx, dy)` (with `|dx| = |dy| = 1`) is legal only when:

1. the target cell is free, **and**
2. cell `(x + dx, y)` is free, **and**
3. cell `(x, y + dy)` is free.

This is the default of `Grid.neighbors(..., allow_corner_cutting=False)`. The `allow_corner_cutting=True` flag exists only for **ablation** and must never be used for reported results.

### 3.3. Coordinate convention

`(x, y) = (column, row)`, origin `(0, 0)` at the top-left corner. `.scen` files use the same convention (verified, see §4.3).

### 3.4. Why the no-corner-cutting rule must stay

The `optimal_distance` column in `.scen` was generated with **exactly** this model. Enabling corner cutting lowers the "optimal" cost substantially — measured at **-738.09** on `maze512-1-0` and **-55.65** on `8room_000` relative to the ground truth. Allowing corner cutting therefore **creates a different benchmark**, and every comparison against the reference figures becomes wrong. Do not relax this rule to make the numbers look better.

### 3.5. Heuristics

| Algorithm | Heuristic | Formula |
|---|---|---|
| A\*, JPS | Octile | `max(dx,dy) + (√2 − 1)·min(dx,dy)` |
| Theta\* | Euclidean | `√(dx² + dy²)` |
| Baseline | 0 (Dijkstra) | `0` |

Octile is **admissible** and **consistent** under the model of §3.1-§3.2, so A\* expands each node at most once. Euclidean is never greater than octile, hence still admissible on a grid, but weaker (expands more nodes) — use it as the ablation comparison.

---

## 4. Benchmark data

### 4.1. Map set

Source: **MovingAI grid benchmarks** (`movingai.com/benchmarks/grids`). All maps are `512 × 512` with format `type octile`.

| File | Family | Blocked cells `@` | `T` | Notes |
|---|---|---:|---:|---|
| `Data/8room_000.map` | room | 54,913 | 589 | large rooms, wide corridors |
| `Data/16room_000.map` | room | 30,065 | 225 | smaller rooms |
| `Data/32room_000.map` | room | 15,704 | 5,769 | many scattered obstacles |
| `Data/64room_000.map` | room | 8,028 | 7,938 | dense small obstacles |
| `Data/maze512-1-0.map` | maze | 131,073 | 0 | maze, corridor width 1 |
| `Data/maze512-8-0.map` | maze | 29,213 | 0 | maze, corridor width 8 |
| `Data/maze512-32-0.map` | maze | 8,304 | 0 | maze, corridor width 32 |

This gives **2 map families** (room + maze), satisfying the "at least 2 families" requirement. `T` (tree) is treated as an **obstacle**, same as `@`.

### 4.2. Scenarios

Each `.scen` file currently keeps **10 scenarios** (**70** in total), sampled at random with a fixed seed from the original set:

| File | Original | Seed | Kept indices |
|---|---:|---:|---|
| `16room_000.map.scen` | 2010 | 4060711996 | 234, 252, 609, 681, 1151, 1303, 1311, 1923, 1972, 1978 |
| `32room_000.map.scen` | 2130 | 4249278201 | 542, 551, 929, 1233, 1241, 1366, 1510, 1669, 1863, 2024 |
| `64room_000.map.scen` | 2150 | 1557590120 | 272, 382, 651, 915, 1154, 1214, 1277, 1326, 1528, 1543 |
| `8room_000.map.scen` | 2140 | 158271306 | 75, 873, 937, 1195, 1395, 1750, 1798, 1883, 1951, 1957 |
| `maze512-1-0.map.scen` | 12120 | 2000825058 | 935, 1695, 1835, 2275, 2528, 2605, 4418, 8739, 10127, 10710 |
| `maze512-32-0.map.scen` | 6170 | 3937756929 | 679, 1151, 1731, 1908, 2615, 3233, 3635, 4181, 4182, 6005 |
| `maze512-8-0.map.scen` | 6470 | 1175502998 | 1265, 2206, 3055, 3468, 3946, 4247, 4732, 5165, 5460, 6275 |

The seed is derived from `SHA-256(filename)[:8]`, so the sample is reproducible without storing seeds by hand. Reproduce it with:

```bash
python scripts/make_sample_scen.py --data-dir Data --count 10 --dry-run
```

### 4.3. Verifying `optimal_distance` (done, with evidence)

A\* was run with 8-connectivity, diagonal `√2`, **no corner cutting**, and compared with the last column of `.scen`:

- **70/70 scenarios match exactly** (`diff = 0.0`), so the column is an **optimal ground truth** for A\*/JPS and can be used for testing and for gap computation.
- 70/70 start/goal cells are free.
- Every distance decomposes as `a + b·√2` with integer `a, b`, confirming the diagonal cost is `√2` (not 1.0).

Re-check any time with `tests/test_astar_properties.py::TestMovingAIOptimum::test_all_70_scenarios_match_optimal_distance` (runs by default).

### 4.4. Data caveats

- **Warning:** the `bucket` column is NOT a unique key. The current data contains duplicate buckets: `197` (16room), `195` (8room), `418` (maze512-32). Use `Scenario.key = (map, start, goal)` or `Scenario.index`. Never use `bucket` as an ID.
- The `bucket` column is also **non-contiguous** after subsampling, so do not assume `0..9`.
- The full dataset is backed up in `Data/original_full/*.scen.bak` (gitignored) for restoring or extending the test set later.
- Any change to the scenario set must update the table in §4.2 and rerun all experiments. **Never change data between tuning and reporting.**

---

## 5. Repository architecture

```
Pathfinding/
├── README.md                     # this document
├── tasks.py                      # task runner (no make required)
├── Makefile                      # thin wrapper around tasks.py
├── pyproject.toml                # package metadata (stdlib only)
├── .github/workflows/ci.yml      # CI: verify + unittest (3.10, 3.12)
├── Advanced_Algorithms_De_tai_BTL_VI.pdf
├── Data/
│   ├── *.map                     # 7 MovingAI maps (512×512)
│   ├── *.scen                    # 10 scenario/file
│   └── original_full/*.scen.bak  # full dataset (not committed)
├── scripts/
│   ├── make_sample_scen.py       # seeded .scen reduction
│   ├── jps_experiments.py        # JPS vs A* tables, statistics, ablations
│   ├── aco_experiments.py        # ACO main/sweep/curves
│   ├── density_scaling.py        # runtime/expanded vs obstacle density
│   ├── memory_probe.py           # per-algorithm peak RSS
│   └── make_figures.py           # SVG report figures (stdlib only)
├── docs/
│   ├── jps_analysis.md           # JPS pruning/optimality analysis
│   ├── theta_star_analysis.md    # Theta* conservative-LOS counterexample
│   ├── aco_results.md            # ACO informed/tuning/curves results
│   ├── density_scaling.md        # obstacle-density scaling results
│   ├── peak_memory.md            # per-algorithm peak-memory probe
│   └── figures/                  # generated SVG figures + index.html
├── src/pathfinding/
│   ├── grid.py                   # Grid, parse/load .map, neighbors
│   ├── scenario.py               # Scenario, parse/load .scen, validate
│   ├── movement.py               # movement constants, move_cost
│   ├── heuristics.py             # octile, euclidean, manhattan
│   ├── los.py                    # supercover LOS (+ bresenham ablation)
│   ├── metrics.py                # gap, success rate, median+IQR, record
│   ├── benchmark.py              # runner + CSV export + summary
│   ├── cli.py                    # verify | run | bench
│   └── algorithms/
│       ├── base.py               # SearchAlgorithm, SearchResult, Timer
│       ├── astar.py              # A*
│       ├── theta_star.py         # Theta* + any-angle parent updates
│       ├── jps.py                # JPS + pruning/jump rules
│       ├── aco.py                # ACO + ACParams
│       └── aco_informed.py       # informed/hybrid ACO extension
└── tests/                        # unittest, runs without installation (see §10.2)
```

**Design principles:**

- Search code depends only on `Grid` + `movement` + `heuristics`; it never reads files and never measures I/O.
- Every algorithm shares the signature `solve(grid, start, goal) -> SearchResult`, so benchmark/CLI code never branches on `if algo == ...`.
- `SearchResult` keeps `expanded` (node pops) and `evaluations` (complete solutions) separate so the two metrics are never conflated.
- Algorithm parameters live in constructors (a dataclass for ACO), which makes grid search and configuration logging straightforward.

---

## 6. Implementation status

| Module | Implemented | Notes |
|---|---|---|
| `grid.py` | parse `.map`, validation, `is_walkable`, `neighbors` (corner-cutting toggle), ASCII debug | — |
| `scenario.py` | parse `.scen`, validate endpoints/size, `key`, `index` | — |
| `movement.py` | constants + `move_cost` | — |
| `heuristics.py` | octile / euclidean / manhattan / zero | — |
| `los.py` | `supercover_cells`, `has_line_of_sight`, `_bresenham_los` (ablation), LOS rules + warnings | — |
| `metrics.py` | gap, success rate, median/IQR, `BenchmarkRecord` | — |
| `benchmark.py` | runner, A\* baseline, CSV, `summarize` | — |
| `cli.py` | `verify`, `run`, `bench` | — |
| `astar.py` | full A* (octile, tie-break, metrics) | — |
| `theta_star.py` | Theta* search, supercover LOS, path + stats | — |
| `aco.py` | full ACO: roulette selection, cycle prevention, dead ends, sparse pheromone, lazy evaporation, seeds, time budget | — |
| `aco_informed.py` | informed/hybrid ACO variant (extension, not in `ALGORITHMS`) | — |
| `jps.py` | full JPS: pruning rules, `_jump`, optional jump cache | — |

**Shared contract** (kept by all implementations):

1. Return `success=False` instead of raising when no path exists.
2. Return `cost`/`path` only when the path is **legal** under §3 (validated step by step).
3. `expanded` = pops actually expanded; `generated` = successors produced.
4. `runtime_ms` covers the search loop only (use `Timer`).

---

## 7. Algorithm specifications

### 7.1. A\*

**Structures:** `open` = min-heap `(f, h, node)`; `g_score`; `parent`; `closed`.

```
open ← {(h(s), h(s), s)};  g[s] ← 0
while open:
    s ← pop_min(open)
    if s == goal: return reconstruct(s)
    if s ∈ closed: continue
    closed.add(s); expanded += 1
    for (s', c) in neighbors(s):          # no corner cutting
        if g[s] + c < g[s']:
            g[s'] ← g[s] + c; parent[s'] ← s; push(s')
return failure
```

**Analysis required in the report:**

- *Admissible:* octile is the cheapest possible cost (the cheapest diagonal is `√2`), so `h ≤ h*`.
- *Consistent:* `|h(u) − h(v)| ≤ c(u,v)` holds for octile with 8-connectivity, so each node is popped/expanded **at most once**, which makes A\* optimal and `closed` safe.
- *Complexity:* `O(|E| log |V|)` with a binary heap, `O(|V|)` memory.
- *Tie-break:* prefer smaller `h` when `f` is equal — fewer expansions, no effect on optimality.

### 7.2. Theta\*

**Structures:** as A\* plus `los(grid, a, b)` and any-angle parent updates.

```
while open:
    s ← pop_min(open)
    if s == goal: return reconstruct(s)
    if s ∈ closed: continue
    closed.add(s); expanded += 1
    for (s', c) in neighbors(s):
        if s' ∈ closed: continue
        # PATH 2: connect parent(s) -> s' if LOS exists
        if los(parent[s], s') and g[parent[s]] + c(parent[s], s') < g[s']:
            g[s'] ← g[parent[s]] + c(parent[s], s'); parent[s'] ← parent[s]; push
        # PATH 1: continue from s
        if g[s] + c(s, s') < g[s']:
            g[s'] ← g[s] + c(s, s'); parent[s'] ← s; push
```

**LOS specification (supercover):**

1. Both endpoints must be free.
2. The set of cells the segment passes through **or touches** must contain no obstacle.
3. If the segment touches **the corner of an obstacle cell**, LOS is **invalid** (conservative; avoids slipping through blocked corner gaps).
4. If the segment only crosses the junction of **four free cells**, LOS is **valid**.

> **Implementation warning:** writing "touching any cell corner means invalid" would **reject every unit diagonal step** (a diagonal always crosses the junction of four cells); Theta\* would degrade to 4-connected and lose any-angle behaviour entirely. The check must be whether that corner belongs to an *obstacle* cell, not whether a corner exists.

> **Implementation note:** the heuristic is fixed to Euclidean, which is
> admissible in the any-angle search space. `ThetaStar` intentionally accepts
> no `heuristic=` override: grid heuristics such as octile can overestimate an
> any-angle path.

**Analysis required:**

- Euclidean heuristic: admissible for the any-angle space, **weaker** than octile on a grid.
- **Not optimal:** provide **one concrete counterexample** (small hand-drawn map) showing a Theta\* path longer than A\* in the same space, or showing that the conservative LOS rule loses the optimal solution.
- LOS cost: every parent update calls LOS at `O(L)`, directly affecting runtime; measure it via `expanded` and the number of LOS calls.
- If Theta\* returns a **larger** cost than A\*, that is not a bug by default but a consequence of the conservative LOS set — explain it in the report.

### 7.3. JPS

**Structures:** as A\* plus `_jump(node, dir)` and `_pruned_successors(node, dir)`, with an optional cache `(node, dir) → jump point`.

```
open ← {(h(s), h(s), s)}
while open:
    s ← pop_min(open); if s == goal: return reconstruct(s)
    for dir in directions(s):
        j ← jump(s, dir)          # jump to a jump point or the goal
        if j is not None and g[s] + dist(s,j) < g[j]:
            g[j] ← ...; parent[j] ← s; push(j)
```

**Pruning rules:**

- *Diagonal* `(dx, dy)`: consider `(dx, dy)`, `(dx, 0)`, `(0, dy)`; when `(dx, 0)` or `(0, dy)` is blocked, still consider `(dx, dy)` where the corresponding neighbouring cell requires it — always obey the no-corner-cutting rule.
- *Horizontal/Vertical*: move straight until a **forced neighbour** appears (a cell where detouring around it is shorter), then branch.
- *Stopping conditions:* out of bounds, obstacle, or goal reached.

**Analysis required:** JPS preserves optimality when pruning is correct; it reduces expanded nodes on open maps; the worst cases are fully open maps (very long jumps) and tight corridors. Compare JPS vs A\* `expanded` per **map family**, never pooled.

### 7.4. ACO

**Parameters (`ACParams`):** `n_ants=30`, `alpha=1.0`, `beta=2.5`, `rho=0.1`, `q=100`, `max_iterations=200`, `time_budget_ms=None`, `seed=0`.

```
initialise tau (uniform)
best ← None
for it in range(max_iterations):
    for ant in range(n_ants):
        P ← construct(start, goal)     # probability ~ tau^alpha * eta^beta
        if valid(P): evaluations += 1; update best
    evaporate(tau); deposit(best); check time_budget
return best
```

**Mandatory rules so paths stay legal:**

- Forbid revisiting a cell already on the current ant path (cycle prevention).
- If an ant has no legal neighbour left, it **fails**; never return a partial path.
- Update `best` only when the path runs from start to goal with every step legal under §3.
- `evaluations` counts **complete** solutions evaluated (failed constructions do not count).
- **There is no `nodes expanded`** — report `n/a` and never compare it directly with A\*.

**Analysis required:** `O(n_ants · L)` cost per iteration; what convergence means (best cost versus iterations, median ± IQR over 30 seeds); **No Free Lunch** implies per-family conclusions; sensitivity to `(alpha, beta, rho, n_ants)`; ablation must justify the chosen parameters rather than "picking what looks good".

**Implementation status (member C, week 5).** `AntColony` implements the model above in full (roulette selection, cycle prevention, dead ends, seed handling, `time_budget_ms`, `evaluations`/`constructions` counters, sparse pheromone with lazy evaporation). Two consequences are worth knowing before reading the ACO numbers:

1. **The heuristic of this model is scale-dependent.** `eta = 1/(1+d)` with `d` in the hundreds gives neighbouring cells weights that differ by `O(1/d)` (≈0.2 % at `d = 500`), so before a first solution exists the colony behaves as a random walk. On the project data it therefore succeeds only on short scenarios; the measured numbers belong to the ACO worklog kept with the report (deliberately not committed to this repository).
2. **A cost-to-go heuristic is available without touching the colony.** `InformedAntColony` (`src/pathfinding/algorithms/aco_informed.py`, **not** registered in `ALGORITHMS`) replaces only `_eta` with the excess-cost form `eta = 1/(1 + c(i,j) + h(j) - h(i))`, where `h` is either the octile distance (`potential="octile"`) or the exact cost-to-go (`potential="dijkstra"`, one Dijkstra per scenario, cached across seeds). This is the "hybrid A\*-ACO" extension from §1 and is the variant that produces reportable ACO gaps.

The runner for the ACO experiments is `scripts/aco_experiments.py` (`main`, `sweep`, `curves`).

---

## 8. Metrics

| # | Metric | How to measure | Notes |
|---|---|---|---|
| 1 | **Path length / cost** | `L(P)` per §3.1; Theta\* uses Euclidean between waypoints | recompute independently during verification |
| 2 | **Runtime (ms)** | search loop only, `Timer` | excludes I/O, map loading, visualisation |
| 3 | **Nodes expanded** | count of expanded node pops | A\*/Theta\*/JPS; ACO = `n/a` |
| 4 | **Evaluations** | number of complete solutions evaluated | mainly ACO |
| 5 | **Success rate (%)** | `100 · N_success / N_total` | a timeout counts as a failure |
| 6 | **Optimality gap** | `(cost − cost_A*) / cost_A*` | **reference is A\***, not `.scen` |

Notes on the gap:

- For A\*/JPS the gap must be **0** (this is the verification test).
- For Theta\* the gap **may be negative** (any-angle shorter than grid) — legal, but explain it.
- For ACO report **median + IQR** over at least 30 runs, never "best of".

---

## 9. Experimental protocol

1. **Seeds:** A\*/Theta\*/JPS are deterministic; ACO uses fixed seeds `0..29` (30 seeds), recorded in the CSV `extra.run` column.
2. **Number of runs:** A\*/Theta\*/JPS once per scenario; ACO **at least 30** times per scenario.
3. **Split:** separate **TUNE** and **TEST** up front (for example 3 scenarios per file for tuning, 7 for reporting). Never tune on the reporting split.
4. **Statistics:** report median + IQR; any claim that "A beats B" requires **Wilcoxon signed-rank** or **Mann-Whitney U** (implement it yourself if SciPy is not used, or state the dependency).
5. **Scaling:** plot **log-log** runtime and expanded nodes against (a) optimal path length, (b) obstacle density of the map. Compare against the theoretical prediction.
6. **Ablation:** at least **one** of: heuristic (octile vs euclidean vs 0), corner-cutting (forbidden vs allowed — comparison only), LOS (supercover vs bresenham), ACO parameters, or tie-break.
7. **Environment:** record CPU, RAM, OS, Python version, wall-clock time and peak memory (`peak_rss_mb` in `env.json`).
8. **Reproducibility:** every figure/table in the report must be regenerable with **one command** from the README (a script in `scripts/` or `cli bench`).
9. **Fairness:** same maps, same start/goal, same movement model, same hardware; publish the stopping condition and budget; never cherry-pick seeds.

---

## 10. Testing

### 10.1. Correctness test cases

| Test case | Expected behaviour |
|---|---|
| Start = Goal | zero-length path, cost 0 |
| Straight path | path found, cost = Manhattan |
| Diagonal path | cost is an exact multiple of `√2` |
| Fully blocking obstacle | `success=False`, no exception |
| No-corner-cutting | no diagonal step cuts a blocked corner |
| Start/Goal inside an obstacle | `check_endpoints` reports an error |
| LOS through an obstacle | LOS = False |
| LOS touching an obstacle corner | LOS = False |
| LOS across four free cells | LOS = True |
| Path validity | every step legal, every point free, correct start/end |
| A\* vs `.scen` | cost matches `optimal_distance` (70/70) |
| JPS vs A\* | identical cost on the same scenario |

### 10.2. Existing unit tests

```bash
python -m unittest discover -s tests -t . -v
# 145 tests, all pass (includes the full 70-scenario checks)
```

| File | Coverage |
|---|---|
| `tests/test_grid.py` | parsing, walkability, corner-cutting toggle, real map |
| `tests/test_scenario.py` | 9-column parsing, key/index, 10 scenarios per file, free endpoints |
| `tests/test_movement.py` | orthogonal/diagonal costs, octile/euclidean heuristics |
| `tests/test_los.py` | interface, supercover cells, LOS corner cases |
| `tests/test_algorithms.py` | registry, parameters, `reconstruct_path`, behaviour for A*/Theta*/JPS/ACO (incl. Theta* no-corner-cutting) |
| `tests/test_astar_properties.py` | heuristics, optimality vs Dijkstra, 70/70 MovingAI optimum, metrics |
| `tests/test_jps.py` | pruning rules, jump rules, optimality vs Dijkstra/A*, 70/70 MovingAI optimum |
| `tests/test_aco.py` | path contract, seeds, budget, informed variant |
| `tests/test_harness.py` | runs/seeds/CSV/validation/timeouts/summaries |
| `tests/test_metrics.py` | gap, median/IQR, CSV, ACO `expanded = n/a` |
| `tests/test_stats.py` | Wilcoxon signed-rank, Mann-Whitney U |
| `tests/test_validation.py` | grid-path and any-angle path validation |

The full 70-scenario MovingAI checks in `test_astar_properties.py` and
`test_jps.py` run by default; they add about a minute to the suite.

---

## 11. Build, install and reproducibility

### 11.1. Requirements

- **Python >= 3.10** (tested from 3.10 to 3.14; CI runs 3.10 and 3.12).
- **No third-party libraries** are needed to run or grade the project: all code is stdlib.
- **`tasks.py`** is the primary runner (Python only). `make` is an optional wrapper when available.

### 11.2. Quickstart (3 commands, ~1.5 minutes)

```bash
git clone <repo-url> && cd Pathfinding
python3 tasks.py test     # 145 tests, all pass (includes 70-scenario checks)
python3 tasks.py verify   # 70 scenarios / 7 maps valid
```

There is no compile step — this is a pure Python project, so "build" means checking the environment, running tests and validating data. If `make` exists, `make test` / `make verify` are equivalent.

### 11.3. Targets

| Command | Action |
|---|---|
| `python3 tasks.py help` | list targets |
| `python3 tasks.py test` | run the full unittest suite |
| `python3 tasks.py verify` | check `.map` / `.scen`, endpoints, sizes, duplicate buckets |
| `python3 tasks.py reproduce` | `verify` + `test` (minimum reproducibility check before submission) |
| `python3 tasks.py run --algo astar --scen Data/8room_000.map.scen --limit 3` | run one algorithm |
| `python3 tasks.py bench --algos astar thetastar --runs 1 --out results/bench.csv` | benchmark + write CSV |
| `python3 tasks.py install` | `pip install -e .` (provides the `pathfinding` command) |
| `python3 tasks.py package` | build wheel + sdist into `dist/` |
| `python3 tasks.py clean` | remove caches/artifacts |

`make` wrapper (optional): `make test`, `make run ALGO=astar SCEN=... LIMIT=3`, `make bench ALGOS="astar thetastar" RUNS=1`.

### 11.4. Installation (optional)

```bash
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -e .       # or: python3 tasks.py install
pathfinding verify --data-dir Data
```

Running without installation also works: `tasks.py` adds `src/` to `PYTHONPATH`; when calling the module directly, set it manually:

```bash
PYTHONPATH=src python -m pathfinding.cli verify --data-dir Data
```

### 11.5. CLI

```bash
pathfinding verify --data-dir Data                                    # check data
pathfinding run --algo astar --scen Data/8room_000.map.scen --limit 3  # single algorithm
pathfinding bench --algo astar thetastar --runs 1 --out results/baseline.csv
```

### 11.6. Expected output (environment sanity check)

```
$ python3 tasks.py test
Ran 145 tests ... OK

$ python3 tasks.py verify
scenario file                   scen        map   dup buckets  check
------------------------------------------------------------------------------
16room_000.map.scen               10          1             1  OK
...
------------------------------------------------------------------------------
Total scenarios: 70 | maps: 7 | sizes: 512x512
All scenarios valid (endpoints walkable, sizes match maps).
```

All four algorithms are implemented, so `tasks.py run` / `tasks.py bench` execute normally.

### 11.7. Reproducing the reported results

Every table/figure in the report must be regenerable with **one command** and a fixed seed:

```bash
PYTHONPATH=src python3 -m pathfinding.cli bench \
  --algo astar thetastar jps aco --runs 30 --time-budget-ms 500 \
  --group-by family --out results/main.csv
```

- `RUNS=30` applies to ACO only; A*/Theta*/JPS run once (the runner separates `runs`).
- ACO needs a time budget on the 512×512 maps; the command above uses 500 ms per ACO run. `tasks.py bench` does not expose `--time-budget-ms`, so use the CLI command above for the full run.
- ACO has no node-expansion metric: the per-run CSV leaves `expanded` empty and the summary prints `n/a`.
- ACO variants (naive vs informed) have their own runner: `PYTHONPATH=src python3 scripts/aco_experiments.py main --algos aco-informed-dijkstra --runs 30 --budget-ms 500 --beta 8 --split test` (see [docs/aco_results.md](docs/aco_results.md)).
- JPS/A* per-map tables, statistics and ablations: `PYTHONPATH=src python3 scripts/jps_experiments.py`.
- Obstacle-density scaling (A*, Theta*, JPS): `PYTHONPATH=src python3 scripts/density_scaling.py` (see [docs/density_scaling.md](docs/density_scaling.md)).
- Per-algorithm peak memory: `PYTHONPATH=src python3 scripts/memory_probe.py` (see [docs/peak_memory.md](docs/peak_memory.md)).
- Report figures: `python3 scripts/make_figures.py` writes SVGs and a local
  gallery to `docs/figures/` (open `docs/figures/index.html`).
- Output lands in `results/` (gitignored) — **commit the CSV used for the figures** into `results/final/` if you want the plots to be verifiable.
- Reproduce the scenario set with: `python scripts/make_sample_scen.py --data-dir Data --count 10 --dry-run`.

#### 11.7.1. Main benchmark snapshot (2026-12-21)

The main benchmark was run with the command above on all 70 TEST scenarios:
Python 3.14.4, WSL2/Linux, AMD Ryzen 7 8745H (8 CPUs, 11.7 GB RAM),
ACO `n_ants=30, beta=2.5, max_iterations=200, time_budget_ms=500`.
It produced 2310 rows (70 scenarios × [3 deterministic + 30 ACO seeds]),
with no invalid path and no timeout. The CSV from this run is stored at
`results/final/main.csv` (kept out of this commit until the full experiment
set is final); the environment snapshot from that run is `results/env.json`.

| Algorithm | Family | N | Success | Median time (ms) | Median gap | Median expanded |
|---|---|---:|---:|---:|---:|---:|
| A* | room | 40 | 100% | 525.0 | 0.0000 | 36,722.0 |
| A* | maze | 30 | 100% | 969.6 | 0.0000 | 92,428.5 |
| Theta* | room | 40 | 100% | 2325.8 | -0.0470 | 37,014.0 |
| Theta* | maze | 30 | 100% | 5330.7 | -0.0347 | 92,375.5 |
| JPS | room | 40 | 100% | 31.6 | 0.0000 | 301.5 |
| JPS | maze | 30 | 100% | 49.8 | 0.0000 | 1010.0 |
| ACO (naive) | room | 1200 | 2.5% | 500.5 | 0.0994* | n/a |
| ACO (naive) | maze | 900 | 0% | 500.3 | n/a | n/a |

\* ACO gap is the median over successful runs only. Naive ACO solved
30/2100 runs (1.4%) overall; the informed variant is the one intended for
reportable ACO gaps (README §7.4).

Additional experiment results: [ACO informed/tuning/curves](docs/aco_results.md),
[obstacle-density scaling](docs/density_scaling.md),
[peak-memory probe](docs/peak_memory.md), and the
[Theta* counterexample](docs/theta_star_analysis.md).

#### 11.7.2. Final result CSVs (`results/final/`)

These files are the curated raw results used by the report tables/figures:

| File | Contents |
|---|---|
| `main.csv` | Main 70-scenario benchmark: A*, Theta*, JPS, ACO naive |
| `aco_informed_dijkstra_beta8.csv` | Primary ACO result (tuned Dijkstra potential) |
| `aco_informed_octile_beta8.csv` | Potential ablation: octile vs Dijkstra |
| `aco_informed_dijkstra_beta2.5.csv` | Default-beta ACO result, for tuning comparison |
| `aco_sweep_alpha.csv`, `aco_sweep_beta.csv`, `aco_sweep_rho.csv`, `aco_sweep_n_ants.csv` | TUNE-split parameter sweeps |
| `aco_curves_16room_000_0.csv` | Flattened convergence traces from `16room_000`, scenario 0 |
| `jps_vs_astar.csv` | Per-scenario JPS/A* comparison |
| `density_scaling.csv` | Synthetic obstacle-density scaling (A*, Theta*, JPS) |
| `memory_probe.csv` | Per-algorithm peak-RSS probe |

The JSON sources (`summary.json`, `env.json`, curve files) stay in the
gitignored `results/` tree; only the CSV deliverables above are committed.

#### 11.7.3. Figures

All report figures are generated from `results/final/*.csv` using only the
standard library:

```bash
python3 scripts/make_figures.py
# wrote docs/figures/*.svg and docs/figures/index.html
```

Open `docs/figures/index.html` locally to browse the figures. The gallery
contains the main benchmark, ACO quality/beta-sweep/convergence, JPS scaling,
density scaling, peak memory and the Theta* counterexample.

### 11.8. API

```python
from pathfinding.grid import load_movingai_map
from pathfinding.scenario import load_scenarios
from pathfinding.algorithms import AStar

grid = load_movingai_map("Data/8room_000.map")
scen = load_scenarios("Data/8room_000.map.scen")
res = AStar().solve(grid, scen[0].start, scen[0].goal)
print(res.success, res.cost, res.path_len, res.expanded, res.runtime_ms)
```

### 11.9. CI

`.github/workflows/ci.yml` runs on Python 3.10 and 3.12: `verify` + `unittest`. Every PR must be green before merging.

### 11.10. Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: pathfinding` | `PYTHONPATH` not set | use `python3 tasks.py ...` or `PYTHONPATH=src python -m ...` |
| `Can Python >= 3.10` | outdated Python | create a venv with 3.10+ |
| `verify` reports a size mismatch | `.scen` does not match `.map` | check filenames and the `Data/` directory |

---

## 12. 6-8 week roadmap and division of work

| Week | Milestone | Deliverable |
|---|---|---|
| 1 | Team formation, topic selection | Register Topic 4; plan and task assignment |
| 2 | **Problem definition** | This README; movement model; LOS rules; metrics; test cases; **code skeleton + CLI + loaders** |
| 3 | Theory | Prove admissibility/consistency; Theta\* counterexample; complexity; **read and summarise the 4 main papers** |
| 4 | Baseline | **Complete A\* + JPS**, matching 70/70 `optimal_distance`; unit tests green |
| 5 | Any-angle + metaheuristic | **Complete Theta\* + supercover LOS**; **ACO** runs on at least 1 map family |
| 6 | Experiments | Main result set on TUNE; scaling; start the ablation |
| 7 | Extensions + polish | Ablation, Wilcoxon tests, (optional) hybrid ACO / 3D SPSO; draft report |
| 8 | Submission | PDF report, **20-25 minute video**, clean-machine run from the README, **submit at least 2 days early** |

**Sample division of work (4 people)** — each owns a slice end-to-end (code + analysis + report section + at least 4 minutes of video):

| Member | Area | Owned files |
|---|---|---|
| A | Infrastructure + A\* + JPS | `grid.py`, `scenario.py`, `algorithms/astar.py`, `jps.py` |
| B | Theta\* + LOS | `los.py`, `algorithms/theta_star.py` |
| C | ACO + tuning + statistics | `algorithms/aco.py`, `metrics.py` |
| D | Benchmarking + plots + report/video | `benchmark.py`, `cli.py`, `scripts/` |

Individual grade = team grade × coefficient (0-1) based on contribution percentage, commit history and the video presentation, so **every member must commit from their own account** (branch + pull request, squash on merge).

---

## 13. Deliverables and rubric

| Item | Weight |
|---|---:|
| Overview and problem understanding | 10% |
| Algorithm analysis and design | **20%** |
| Method and implementation | 10% |
| Experiments using standard metrics | **25%** |
| Source code and reproducibility | 10% |
| Presentation video | **25%** |
| Extensions / improvements (bonus) | +1 |

**The PDF report must cover 6 required points:** formal definition + difficulty · correctness (complete/optimal/bounded) · complexity (time, memory, data structures) · empirical verification (log-log) · ablation · optimality gap.

---

## 14. Technical risks and settled decisions

| Risk | Symptom | Mitigation |
|---|---|---|
| Wrong LOS kills any-angle behaviour | every path has only 4 directions, cost >= A\* | follow §7.2 rules 3-4; test `test_unit_diagonal_with_free_corner` |
| Enabling corner cutting to look better | cost < `optimal_distance` | forbidden in reported results; only in a documented ablation |
| ACO too slow on 512×512 mazes | timeouts, paths of 4000+ steps | run ACO on `8room`/`16room` or crop regions; keep mazes for A\*/Theta\*/JPS scaling |
| `bucket` used as an ID | wrong scenario, duplicate keys | use `Scenario.key`/`index` |
| JPS overlooked | missing comparison section, lost marks | JPS baseline in week 4, compared per map family |
| Missing statistics | "A beats B" without a test | Wilcoxon/Mann-Whitney + median/IQR |
| Data changed mid-project | results not reproducible | the §4.2 table is the contract; rerun everything after a change |

---

## 15. References

- Nash, Koenig, Tovey. *Theta\**: Any-Angle Path Planning on Grids.* JAIR 2010. arXiv:1401.3843
- Harabor, Grastien. *Online Graph Pruning for Pathfinding on Grid Maps (JPS).* AAAI 2011.
- Hart, Nilsson, Raphael. *A Formal Basis for the Heuristic Determination of Minimum Cost Paths.* 1968.
- Stützle, Dorigo. *ACO algorithms for the traveling salesman problem.* IEEE TEC 2002.
- Phung & Ha. *SPSO (Scalable Particle Swarm Optimization).* Applied Soft Computing 2021. arXiv:2104.10033
- MovingAI benchmarks: <https://movingai.com/benchmarks/grids>
- Reference code: <https://github.com/duongpm/SPSO>

---

*Last updated: all four algorithms implemented and tested; main benchmark run completed; figures and report next.*
