"""Benchmark runner: run a set of algorithms over a scenario set and export CSV.

This is measurement infrastructure, not algorithm logic. It will raise
``NotImplementedError`` until the algorithm cores are implemented.
"""

from __future__ import annotations

import csv
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from pathfinding.algorithms import SearchAlgorithm
from pathfinding.grid import load_movingai_map
from pathfinding.metrics import BenchmarkRecord, optimality_gap
from pathfinding.scenario import Scenario, group_by_map, load_scenarios


@dataclass
class BenchmarkConfig:
    scenarios: Sequence[Scenario]
    map_dir: Path
    algorithms: Sequence[SearchAlgorithm]
    runs: int = 1
    output: Path | None = None


def benchmark(config: BenchmarkConfig) -> list[BenchmarkRecord]:
    """Run every (algorithm x scenario x run) combination and return records.

    For stochastic algorithms use ``runs >= 30`` (README section 9).
    """
    by_map = group_by_map(config.scenarios)
    grid_cache = {}

    # Baseline: one A* run per scenario, used as reference_cost for the gap.
    star = _find_astar(config.algorithms)
    records: list[BenchmarkRecord] = []

    for map_name, scens in by_map.items():
        grid = grid_cache.get(map_name)
        if grid is None:
            grid = load_movingai_map(config.map_dir / map_name)
            grid_cache[map_name] = grid

        for sc in scens:
            reference = None
            if star is not None:
                ref = star.solve(grid, sc.start, sc.goal)
                reference = ref.cost if ref.success else None

            for algo in config.algorithms:
                for run in range(config.runs):
                    res = algo.solve(grid, sc.start, sc.goal)
                    success = bool(res.success)
                    cost = res.cost if success else float("inf")
                    gap = (
                        optimality_gap(cost, reference)
                        if success and reference
                        else float("nan")
                    )
                    records.append(
                        BenchmarkRecord(
                            algorithm=res.algorithm,
                            map_name=map_name,
                            scenario_index=sc.index,
                            start=sc.start,
                            goal=sc.goal,
                            success=success,
                            cost=cost,
                            reference_cost=reference if reference else float("nan"),
                            gap=gap,
                            runtime_ms=res.runtime_ms,
                            expanded=res.expanded,
                            evaluations=res.evaluations,
                            path_len=res.path_len,
                            extra={"run": run, "bucket": sc.bucket},
                        )
                    )

    if config.output:
        write_csv(records, config.output)
    return records


def _find_astar(algorithms: Iterable[SearchAlgorithm]) -> SearchAlgorithm | None:
    for algo in algorithms:
        if algo.name == "astar":
            return algo
    return None


def write_csv(records: Sequence[BenchmarkRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.as_row() for r in records]
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(records: Sequence[BenchmarkRecord]) -> dict[str, dict[str, float]]:
    """Aggregate per algorithm: success rate, median runtime, median gap."""
    out: dict[str, dict[str, float]] = {}
    for algo in {r.algorithm for r in records}:
        rs = [r for r in records if r.algorithm == algo]
        ok = [r for r in rs if r.success]
        out[algo] = {
            "n": len(rs),
            "success_rate": 100.0 * len(ok) / len(rs) if rs else 0.0,
            "median_runtime_ms": statistics.median([r.runtime_ms for r in rs]) if rs else 0.0,
            "median_cost": statistics.median([r.cost for r in ok]) if ok else float("nan"),
            "median_gap": statistics.median([r.gap for r in ok if r.gap == r.gap]) if ok else float("nan"),
            "median_expanded": statistics.median([r.expanded for r in rs]) if rs else 0.0,
        }
    return out
