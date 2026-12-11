#!/usr/bin/env python3
"""JPS vs A* reproducible experiment runner (Part 4).

Evaluates JPS (uncached and cached) against A* on all 70 MovingAI scenarios
across both map families (``room`` and ``maze``):
    - Verifies 70/70 exact optimality against MovingAI ``optimal_distance``
      and independent path validation (``validate_result``).
    - Exports per-scenario CSV + ``env.json`` + ``summary.json`` to
      ``results/jps/``.
    - Computes per-map, per-family (median + IQR), Wilcoxon signed-rank tests,
      scaling-by-length buckets, and jump-cache ablation tables.

Usage:
    PYTHONPATH=src python scripts/jps_experiments.py
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathfinding.algorithms import AStar, JPS  # noqa: E402
from pathfinding.algorithms.base import Point, SearchAlgorithm, SearchResult, Timer  # noqa: E402
from pathfinding.benchmark import collect_environment, map_family  # noqa: E402
from pathfinding.grid import load_movingai_map  # noqa: E402
from pathfinding.heuristics import octile  # noqa: E402
from pathfinding.metrics import MetricSummary, optimality_gap, wilcoxon_signed_rank  # noqa: E402
from pathfinding.scenario import load_scenarios  # noqa: E402
from pathfinding.validation import validate_result  # noqa: E402

DATA_DIR = ROOT / "Data"
RESULTS_DIR = ROOT / "results" / "jps"
EPS = 1e-12
INF = float("inf")


class _FallbackAStar(SearchAlgorithm):
    """Canonical README section 7.1 A* reference when main's AStar is a skeleton."""

    name = "astar"

    def solve(self, grid, start: Point, goal: Point) -> SearchResult:
        error = self.check_endpoints(grid, start, goal)
        if error is not None:
            return self.make_result(success=False, error=error)
        if start == goal:
            return self.make_result(success=True, path=[start], cost=0.0)

        g_score: dict[Point, float] = {start: 0.0}
        parent: dict[Point, Point | None] = {start: None}
        closed: set[Point] = set()
        h0 = octile(start[0] - goal[0], start[1] - goal[1])
        open_heap: list[tuple[float, float, int, float, Point]] = [(h0, h0, 0, 0.0, start)]
        counter = 1
        expanded = 0
        generated = 1
        max_open = 1
        success = False
        path: list[Point] = []
        cost = INF

        with Timer() as timer:
            while open_heap:
                _f, _h, _seq, g_push, node = heapq.heappop(open_heap)
                cur_g = g_score.get(node, INF)
                if g_push > cur_g + EPS or node in closed:
                    continue
                if node == goal:
                    path = self.reconstruct_path(parent, start, goal)
                    if path:
                        success = True
                        cost = cur_g
                    break
                closed.add(node)
                expanded += 1
                x, y = node
                for nx, ny, step in grid.neighbors(x, y, allow_corner_cutting=False):
                    nxt = (nx, ny)
                    if nxt in closed:
                        continue
                    tg = cur_g + step
                    if tg + EPS < g_score.get(nxt, INF):
                        g_score[nxt] = tg
                        parent[nxt] = node
                        hv = octile(nx - goal[0], ny - goal[1])
                        heapq.heappush(open_heap, (tg + hv, hv, counter, tg, nxt))
                        counter += 1
                        generated += 1
                if len(open_heap) > max_open:
                    max_open = len(open_heap)

        return self.make_result(
            success=success,
            path=path,
            cost=cost,
            expanded=expanded,
            generated=generated,
            runtime_ms=timer.elapsed_ms,
            max_open=max_open,
        )


def _resolve_astar(grid, sample_sc) -> tuple[SearchAlgorithm, str]:
    """Use project AStar if implemented; otherwise use README 7.1 reference."""
    candidate = AStar()
    try:
        candidate.solve(grid, sample_sc.start, sample_sc.goal)
        return candidate, "pathfinding.algorithms.AStar"
    except NotImplementedError:
        return _FallbackAStar(), "_FallbackAStar (README 7.1 reference)"


def _print_table(headers: list[str], rows: list[list[object]]) -> None:
    widths = [
        max(len(str(h)), *(len(str(r[i])) for r in rows))
        for i, h in enumerate(headers)
    ]
    head = "  ".join(str(h).ljust(w) for h, w in zip(headers, widths))
    print(head)
    print("-" * len(head))
    for row in rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)))


def _load_all_scenarios(data_dir: Path):
    scenarios = []
    for p in sorted(data_dir.glob("*.scen")):
        scenarios.extend(load_scenarios(p))
    return scenarios


def _run_suite(data_dir: Path) -> tuple[list[dict], str]:
    scenarios = _load_all_scenarios(data_dir)
    if not scenarios:
        raise RuntimeError(f"No .scen files found in {data_dir}")

    first_grid = load_movingai_map(data_dir / scenarios[0].map_name)
    astar_algo, astar_source = _resolve_astar(first_grid, scenarios[0])
    algorithms: list[tuple[str, SearchAlgorithm]] = [
        ("astar", astar_algo),
        ("jps", JPS(use_jump_cache=False)),
        ("jps_cached", JPS(use_jump_cache=True)),
    ]

    grid_cache: dict[str, object] = {scenarios[0].map_name: first_grid}
    rows: list[dict] = []

    for sc in scenarios:
        grid = grid_cache.get(sc.map_name)
        if grid is None:
            grid = load_movingai_map(data_dir / sc.map_name)
            grid_cache[sc.map_name] = grid

        astar_cost = None
        for label, algo in algorithms:
            res = algo.solve(grid, sc.start, sc.goal)
            val_name = "jps" if label.startswith("jps") else label
            ok, reason, recomputed = validate_result(
                grid,
                res,
                algorithm=val_name,
                start=sc.start,
                goal=sc.goal,
                allow_corner_cutting=False,
            )
            if not (res.success and ok):
                raise AssertionError(
                    f"{label} failed on {sc.label}: success={res.success}, reason={reason}"
                )
            if abs(recomputed - sc.optimal_distance) > 1e-5:
                raise AssertionError(
                    f"{label} non-optimal on {sc.label}: "
                    f"cost={recomputed} vs scen={sc.optimal_distance}"
                )
            if label == "astar":
                astar_cost = res.cost

            ref = astar_cost if astar_cost is not None else sc.optimal_distance
            gap = optimality_gap(res.cost, ref) if ref > 0 else 0.0

            rows.append(
                {
                    "algorithm": label,
                    "family": map_family(sc.map_name),
                    "map": sc.map_name,
                    "scenario_index": sc.index,
                    "optimal_distance": round(sc.optimal_distance, 6),
                    "cost": round(res.cost, 6),
                    "gap": round(gap, 9),
                    "runtime_ms": round(res.runtime_ms, 4),
                    "expanded": res.expanded,
                    "generated": res.generated,
                    "path_len": res.path_len,
                    "max_open": int(res.extra.get("max_open", 0)),
                    "jump_points": int(res.extra.get("jump_points", 0)),
                    "jump_calls": int(res.extra.get("jump_calls", 0)),
                    "cells_scanned": int(res.extra.get("cells_scanned", 0)),
                    "valid": int(ok),
                }
            )
    return rows, astar_source


def _pair_by_key(rows: list[dict], algo_a: str, algo_b: str, *, family: str | None = None, map_name: str | None = None):
    def _key(r: dict) -> tuple[str, int]:
        return (r["map"], r["scenario_index"])

    a_map = {}
    b_map = {}
    for r in rows:
        if family is not None and r["family"] != family:
            continue
        if map_name is not None and r["map"] != map_name:
            continue
        if r["algorithm"] == algo_a:
            a_map[_key(r)] = r
        elif r["algorithm"] == algo_b:
            b_map[_key(r)] = r
    keys = sorted(set(a_map) & set(b_map))
    return [a_map[k] for k in keys], [b_map[k] for k in keys]


def _build_summaries(rows: list[dict]) -> dict:
    maps = sorted({r["map"] for r in rows}, key=lambda m: (map_family(m), m))
    per_map = []
    for m in maps:
        a_rows, j_rows = _pair_by_key(rows, "astar", "jps", map_name=m)
        exp_ratios = [a["expanded"] / j["expanded"] for a, j in zip(a_rows, j_rows) if j["expanded"] > 0]
        spd_ratios = [a["runtime_ms"] / j["runtime_ms"] for a, j in zip(a_rows, j_rows) if j["runtime_ms"] > 0]
        per_map.append(
            {
                "map": m,
                "family": map_family(m),
                "n": len(a_rows),
                "astar_exp_med": MetricSummary.from_values("a_exp", [r["expanded"] for r in a_rows]).median,
                "jps_exp_med": MetricSummary.from_values("j_exp", [r["expanded"] for r in j_rows]).median,
                "exp_ratio_med": statistics.median(exp_ratios),
                "astar_rt_med": MetricSummary.from_values("a_rt", [r["runtime_ms"] for r in a_rows]).median,
                "jps_rt_med": MetricSummary.from_values("j_rt", [r["runtime_ms"] for r in j_rows]).median,
                "speedup_med": statistics.median(spd_ratios),
                "jps_scanned_med": MetricSummary.from_values("scan", [r["cells_scanned"] for r in j_rows]).median,
                "jps_jp_med": MetricSummary.from_values("jp", [r["jump_points"] for r in j_rows]).median,
                "max_abs_gap": max(abs(r["gap"]) for r in j_rows),
            }
        )

    per_family = []
    for fam in ("room", "maze", None):
        a_rows, j_rows = _pair_by_key(rows, "astar", "jps", family=fam)
        _, jc_rows = _pair_by_key(rows, "astar", "jps_cached", family=fam)

        a_exp = MetricSummary.from_values("a_exp", [r["expanded"] for r in a_rows])
        j_exp = MetricSummary.from_values("j_exp", [r["expanded"] for r in j_rows])
        a_rt = MetricSummary.from_values("a_rt", [r["runtime_ms"] for r in a_rows])
        j_rt = MetricSummary.from_values("j_rt", [r["runtime_ms"] for r in j_rows])
        jc_rt = MetricSummary.from_values("jc_rt", [r["runtime_ms"] for r in jc_rows])
        j_scan = MetricSummary.from_values("j_scan", [r["cells_scanned"] for r in j_rows])
        jc_scan = MetricSummary.from_values("jc_scan", [r["cells_scanned"] for r in jc_rows])

        exp_ratios = [a["expanded"] / j["expanded"] for a, j in zip(a_rows, j_rows) if j["expanded"] > 0]
        spd_ratios = [a["runtime_ms"] / j["runtime_ms"] for a, j in zip(a_rows, j_rows) if j["runtime_ms"] > 0]

        w_exp = wilcoxon_signed_rank([r["expanded"] for r in a_rows], [r["expanded"] for r in j_rows])
        w_rt = wilcoxon_signed_rank([r["runtime_ms"] for r in a_rows], [r["runtime_ms"] for r in j_rows])
        w_cache = wilcoxon_signed_rank([r["runtime_ms"] for r in j_rows], [r["runtime_ms"] for r in jc_rows])

        per_family.append(
            {
                "family": fam or "all",
                "n": len(a_rows),
                "astar_exp_med": a_exp.median,
                "astar_exp_iqr": a_exp.iqr,
                "jps_exp_med": j_exp.median,
                "jps_exp_iqr": j_exp.iqr,
                "exp_ratio_med": statistics.median(exp_ratios),
                "exp_ratio_min": min(exp_ratios),
                "exp_ratio_max": max(exp_ratios),
                "astar_rt_med": a_rt.median,
                "astar_rt_iqr": a_rt.iqr,
                "jps_rt_med": j_rt.median,
                "jps_rt_iqr": j_rt.iqr,
                "jps_cached_rt_med": jc_rt.median,
                "jps_cached_rt_iqr": jc_rt.iqr,
                "jps_scanned_med": j_scan.median,
                "jps_cached_scanned_med": jc_scan.median,
                "speedup_med": statistics.median(spd_ratios),
                "speedup_min": min(spd_ratios),
                "speedup_max": max(spd_ratios),
                "wilcoxon_exp_p": w_exp.p_value,
                "wilcoxon_rt_p": w_rt.p_value,
                "wilcoxon_cache_rt_p": w_cache.p_value,
            }
        )

    # Scaling by optimal path length buckets
    buckets = [
        ("short (<200)", lambda d: d < 200),
        ("medium (200-600)", lambda d: 200 <= d < 600),
        ("long (>=600)", lambda d: d >= 600),
    ]
    scaling = []
    a_all, j_all = _pair_by_key(rows, "astar", "jps")
    for b_name, pred in buckets:
        pairs = [(a, j) for a, j in zip(a_all, j_all) if pred(a["optimal_distance"])]
        if not pairs:
            continue
        a_sub = [p[0] for p in pairs]
        j_sub = [p[1] for p in pairs]
        scaling.append(
            {
                "bucket": b_name,
                "n": len(pairs),
                "astar_exp_med": statistics.median(r["expanded"] for r in a_sub),
                "jps_exp_med": statistics.median(r["expanded"] for r in j_sub),
                "exp_ratio_med": statistics.median(
                    a["expanded"] / j["expanded"] for a, j in pairs if j["expanded"] > 0
                ),
                "astar_rt_med": statistics.median(r["runtime_ms"] for r in a_sub),
                "jps_rt_med": statistics.median(r["runtime_ms"] for r in j_sub),
                "speedup_med": statistics.median(
                    a["runtime_ms"] / j["runtime_ms"] for a, j in pairs if j["runtime_ms"] > 0
                ),
            }
        )

    # Extreme cases (min/max expansion ratio and min/max speedup)
    paired = list(zip(a_all, j_all))
    min_exp_pair = min(paired, key=lambda p: p[0]["expanded"] / max(1, p[1]["expanded"]))
    max_exp_pair = max(paired, key=lambda p: p[0]["expanded"] / max(1, p[1]["expanded"]))
    min_spd_pair = min(paired, key=lambda p: p[0]["runtime_ms"] / max(1e-6, p[1]["runtime_ms"]))
    max_spd_pair = max(paired, key=lambda p: p[0]["runtime_ms"] / max(1e-6, p[1]["runtime_ms"]))

    extremes = {
        "min_exp_ratio": {
            "map": min_exp_pair[0]["map"],
            "scenario_index": min_exp_pair[0]["scenario_index"],
            "optimal_distance": min_exp_pair[0]["optimal_distance"],
            "astar_exp": min_exp_pair[0]["expanded"],
            "jps_exp": min_exp_pair[1]["expanded"],
            "ratio": round(min_exp_pair[0]["expanded"] / max(1, min_exp_pair[1]["expanded"]), 2),
        },
        "max_exp_ratio": {
            "map": max_exp_pair[0]["map"],
            "scenario_index": max_exp_pair[0]["scenario_index"],
            "optimal_distance": max_exp_pair[0]["optimal_distance"],
            "astar_exp": max_exp_pair[0]["expanded"],
            "jps_exp": max_exp_pair[1]["expanded"],
            "ratio": round(max_exp_pair[0]["expanded"] / max(1, max_exp_pair[1]["expanded"]), 2),
        },
        "min_speedup": {
            "map": min_spd_pair[0]["map"],
            "scenario_index": min_spd_pair[0]["scenario_index"],
            "astar_rt_ms": min_spd_pair[0]["runtime_ms"],
            "jps_rt_ms": min_spd_pair[1]["runtime_ms"],
            "speedup": round(min_spd_pair[0]["runtime_ms"] / max(1e-6, min_spd_pair[1]["runtime_ms"]), 2),
        },
        "max_speedup": {
            "map": max_spd_pair[0]["map"],
            "scenario_index": max_spd_pair[0]["scenario_index"],
            "astar_rt_ms": max_spd_pair[0]["runtime_ms"],
            "jps_rt_ms": max_spd_pair[1]["runtime_ms"],
            "speedup": round(max_spd_pair[0]["runtime_ms"] / max(1e-6, max_spd_pair[1]["runtime_ms"]), 2),
        },
    }

    return {
        "per_map": per_map,
        "per_family": per_family,
        "scaling": scaling,
        "extremes": extremes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, astar_source = _run_suite(data_dir)
    csv_path = out_dir / "jps_vs_astar.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summaries = _build_summaries(rows)
    env = collect_environment()
    env["astar_source"] = astar_source
    (out_dir / "env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    print(f"A* reference: {astar_source}")
    print(f"Scenarios verified: {len(rows) // 3}/70 (100% valid, gap = 0.0)\n")

    print("=== PER-MAP SUMMARY (MEDIAN) ===")
    _print_table(
        ["map", "fam", "n", "A*_exp", "JPS_exp", "ExpRatio", "A*_ms", "JPS_ms", "Speedup", "Scanned", "JP_len"],
        [
            [
                r["map"],
                r["family"],
                r["n"],
                f"{r['astar_exp_med']:.1f}",
                f"{r['jps_exp_med']:.1f}",
                f"{r['exp_ratio_med']:.2f}x",
                f"{r['astar_rt_med']:.2f}",
                f"{r['jps_rt_med']:.2f}",
                f"{r['speedup_med']:.2f}x",
                f"{r['jps_scanned_med']:.0f}",
                f"{r['jps_jp_med']:.1f}",
            ]
            for r in summaries["per_map"]
        ],
    )

    print("\n=== PER-FAMILY SUMMARY (MEDIAN ± IQR & WILCOXON) ===")
    _print_table(
        ["family", "n", "A*_exp (med±iqr)", "JPS_exp (med±iqr)", "ExpRatio", "A*_ms (med±iqr)", "JPS_ms (med±iqr)", "Speedup", "p_exp", "p_rt"],
        [
            [
                r["family"],
                r["n"],
                f"{r['astar_exp_med']:.1f} ± {r['astar_exp_iqr']:.1f}",
                f"{r['jps_exp_med']:.1f} ± {r['jps_exp_iqr']:.1f}",
                f"{r['exp_ratio_med']:.2f}x",
                f"{r['astar_rt_med']:.2f} ± {r['astar_rt_iqr']:.2f}",
                f"{r['jps_rt_med']:.2f} ± {r['jps_rt_iqr']:.2f}",
                f"{r['speedup_med']:.2f}x",
                f"{r['wilcoxon_exp_p']:.2e}",
                f"{r['wilcoxon_rt_p']:.2e}",
            ]
            for r in summaries["per_family"]
        ],
    )

    print("\n=== JUMP CACHE ABLATION ===")
    _print_table(
        ["family", "JPS_ms", "Cached_ms", "JPS_scanned", "Cached_scanned", "p_cache_rt"],
        [
            [
                r["family"],
                f"{r['jps_rt_med']:.2f}",
                f"{r['jps_cached_rt_med']:.2f}",
                f"{r['jps_scanned_med']:.0f}",
                f"{r['jps_cached_scanned_med']:.0f}",
                f"{r['wilcoxon_cache_rt_p']:.2e}",
            ]
            for r in summaries["per_family"]
        ],
    )

    print("\n=== SCALING BY OPTIMAL PATH LENGTH ===")
    _print_table(
        ["bucket", "n", "A*_exp", "JPS_exp", "ExpRatio", "A*_ms", "JPS_ms", "Speedup"],
        [
            [
                r["bucket"],
                r["n"],
                f"{r['astar_exp_med']:.1f}",
                f"{r['jps_exp_med']:.1f}",
                f"{r['exp_ratio_med']:.2f}x",
                f"{r['astar_rt_med']:.2f}",
                f"{r['jps_rt_med']:.2f}",
                f"{r['speedup_med']:.2f}x",
            ]
            for r in summaries["scaling"]
        ],
    )

    print(f"\nWritten: {csv_path}, {out_dir / 'summary.json'}, {out_dir / 'env.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
