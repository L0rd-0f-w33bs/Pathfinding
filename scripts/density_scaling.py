"""Obstacle-density scaling experiment for A*, Theta* and JPS.

The README's experimental protocol (section 9.5) asks for log-log plots of
runtime and expanded nodes against the obstacle density of the map.  This
runner generates synthetic octile grids with a controlled fraction of blocked
cells, picks a reachable random start/goal pair, runs the three deterministic
global planners and writes:

    results/density/density_scaling.csv   per-run rows
    results/density/summary.json          medians/IQRs and log-log slopes
    results/density/env.json              environment snapshot

ACO is deliberately not part of this runtime/expanded scaling: its runtime is
bounded by ``time_budget_ms`` and it has no node-expansion metric (README 7.4).
Its behaviour on the real maps is covered by the ACO experiment scripts.

Usage:
    PYTHONPATH=src python3 scripts/density_scaling.py
    PYTHONPATH=src python3 scripts/density_scaling.py \\
        --width 96 --height 96 --replicates 40 \\
        --densities 0.05 0.1 0.2 0.3 0.4
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathfinding.algorithms import AStar, JPS, ThetaStar  # noqa: E402
from pathfinding.benchmark import collect_environment  # noqa: E402
from pathfinding.grid import parse_movingai_map  # noqa: E402
from pathfinding.metrics import optimality_gap  # noqa: E402
from pathfinding.validation import validate_result  # noqa: E402

DEFAULT_DENSITIES = (0.05, 0.10, 0.20, 0.30, 0.40)
ALGORITHMS = (
    ("astar", AStar),
    ("thetastar", ThetaStar),
    ("jps", JPS),
)


def _make_grid(width: int, height: int, density: float, rng: random.Random):
    """Return a synthetic grid with exactly ``density`` blocked cells."""
    total = width * height
    n_blocked = int(round(total * density))
    n_blocked = max(0, min(n_blocked, total - 2))
    blocked = set(rng.sample(range(total), n_blocked))
    rows = [
        "".join(
            "@" if (y * width + x) in blocked else "."
            for x in range(width)
        )
        for y in range(height)
    ]
    text = (
        f"type octile\nheight {height}\nwidth {width}\nmap\n"
        + "\n".join(rows)
        + "\n"
    )
    grid = parse_movingai_map(text, name=f"density_{int(round(density * 100)):02d}")
    return grid, n_blocked / total


def _pick_reachable_pair(grid, rng: random.Random):
    """Pick a random start and a goal from its 8-connected component."""
    free = list(grid.free_cells())
    if len(free) < 2:
        return None
    for _ in range(60):
        start = rng.choice(free)
        seen = {start}
        stack = [start]
        while stack:
            x, y = stack.pop()
            for nx, ny, _cost in grid.neighbors(x, y, allow_corner_cutting=False):
                nxt = (nx, ny)
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        if len(seen) >= 2:
            goal = rng.choice([p for p in seen if p != start])
            return start, goal
    return None


def _iqr(values):
    vals = sorted(values)
    if len(vals) < 4:
        return float("nan")
    q1, _q2, q3 = statistics.quantiles(vals, n=4, method="inclusive")
    return q3 - q1


def _log_slope(xs, ys):
    """Least-squares slope of log10(y) vs log10(x)."""
    pairs = [(math.log10(x), math.log10(y)) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len(pairs) < 2:
        return None
    xbar = sum(p[0] for p in pairs) / len(pairs)
    ybar = sum(p[1] for p in pairs) / len(pairs)
    denom = sum((p[0] - xbar) ** 2 for p in pairs)
    if denom == 0:
        return None
    return sum((p[0] - xbar) * (p[1] - ybar) for p in pairs) / denom


def cmd_run(args) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    rows: list[dict] = []
    for density in args.densities:
        done = 0
        attempts = 0
        while done < args.replicates and attempts < args.replicates * 40:
            attempts += 1
            grid, actual_density = _make_grid(args.width, args.height, density, rng)
            pair = _pick_reachable_pair(grid, rng)
            if pair is None:
                continue
            start, goal = pair
            # A* first: its cost is the reference for the optimality gap.
            for name, cls in ALGORITHMS:
                algo = cls()
                res = algo.solve(grid, start, goal)
                valid, _reason, cost = validate_result(
                    grid, res, algorithm=name, start=start, goal=goal
                )
                success = bool(res.success and valid)
                rows.append(
                    {
                        "density_target": density,
                        "density_actual": actual_density,
                        "replicate": done,
                        "algorithm": name,
                        "success": int(success),
                        "valid": int(valid),
                        "cost": res.cost if success else "",
                        "gap": "",
                        "runtime_ms": res.runtime_ms,
                        "expanded": "" if res.expanded is None else res.expanded,
                        "path_len": res.path_len,
                        "width": args.width,
                        "height": args.height,
                        "start_x": start[0],
                        "start_y": start[1],
                        "goal_x": goal[0],
                        "goal_y": goal[1],
                    }
                )
            # Fill gaps for the non-baseline algorithms once A* is known.
            astar_cost = next(
                r["cost"] for r in rows[-len(ALGORITHMS):]
                if r["algorithm"] == "astar" and r["success"]
            )
            for row in rows[-len(ALGORITHMS):]:
                if row["algorithm"] != "astar" and row["success"] and astar_cost:
                    row["gap"] = optimality_gap(float(row["cost"]), float(astar_cost))
            done += 1

    csv_path = out_dir / "density_scaling.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate per (density, algorithm).
    per_density: dict[str, dict] = {}
    for density in args.densities:
        per_density[f"{density:g}"] = {}
        for name, _cls in ALGORITHMS:
            subset = [
                r for r in rows
                if r["density_target"] == density and r["algorithm"] == name
            ]
            ok = [r for r in subset if r["success"]]
            rt = [float(r["runtime_ms"]) for r in ok]
            exp = [float(r["expanded"]) for r in ok if r["expanded"] != ""]
            gaps = [float(r["gap"]) for r in ok if r["gap"] != ""]
            costs = [float(r["cost"]) for r in ok if r["cost"] != ""]
            per_density[f"{density:g}"][name] = {
                "n": len(subset),
                "success_rate": 100.0 * len(ok) / len(subset) if subset else 0.0,
                "median_runtime_ms": statistics.median(rt) if rt else None,
                "iqr_runtime_ms": _iqr(rt) if rt else None,
                "median_expanded": statistics.median(exp) if exp else None,
                "iqr_expanded": _iqr(exp) if exp else None,
                "median_cost": statistics.median(costs) if costs else None,
                "median_gap": statistics.median(gaps) if gaps else None,
            }

    slopes = {}
    dens_keys = [f"{d:g}" for d in args.densities]
    for name, _cls in ALGORITHMS:
        xs = [d for d in args.densities
              if per_density[f"{d:g}"][name]["median_runtime_ms"] is not None]
        rt = [per_density[f"{d:g}"][name]["median_runtime_ms"] for d in xs]
        exp = [per_density[f"{d:g}"][name]["median_expanded"]
               for d in xs
               if per_density[f"{d:g}"][name]["median_expanded"] is not None]
        slopes[name] = {
            "runtime_vs_density_slope": _log_slope(xs, rt),
            "expanded_vs_density_slope": (
                _log_slope(
                    [d for d in xs
                     if per_density[f"{d:g}"][name]["median_expanded"] is not None],
                    exp,
                )
            ),
        }

    summary = {
        "config": {
            "width": args.width,
            "height": args.height,
            "densities": list(args.densities),
            "replicates": args.replicates,
            "seed": args.seed,
        },
        "per_density": per_density,
        "log_log_slopes": slopes,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_dir / "env.json").write_text(
        json.dumps(collect_environment(), indent=2), encoding="utf-8"
    )

    print(
        f"{'density':>7s} {'algo':10s} {'n':>4s} {'succ%':>7s} "
        f"{'med_ms':>9s} {'med_exp':>10s} {'med_gap':>9s}"
    )
    print("-" * 64)
    for density in args.densities:
        for name, _cls in ALGORITHMS:
            s = per_density[f"{density:g}"][name]
            print(
                f"{density:7.2f} {name:10s} {s['n']:4d} "
                f"{s['success_rate']:7.1f} "
                f"{(s['median_runtime_ms'] or 0.0):9.3f} "
                f"{(s['median_expanded'] or 0.0):10.1f} "
                f"{(s['median_gap'] or 0.0):9.4f}"
            )
    print(f"\nWritten: {csv_path}, {out_dir / 'summary.json'}, {out_dir / 'env.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Obstacle-density scaling experiment")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--densities", nargs="+", type=float, default=list(DEFAULT_DENSITIES))
    ap.add_argument("--replicates", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "density"))
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
