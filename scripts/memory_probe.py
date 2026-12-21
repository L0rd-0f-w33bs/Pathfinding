"""Peak-memory probe for the benchmark algorithms.

Each algorithm runs in a fresh Python subprocess so ``ru_maxrss`` measures
that solve (plus the shared imports and map loading) rather than a previous
algorithm's data structures.  A baseline child loads the same map/scenario and
imports the same modules without solving; the difference is the approximate
memory added by the algorithm's own search structures.

The probe uses scenario 0 of every map by default and reports MiB.

Usage:
    PYTHONPATH=src python3 scripts/memory_probe.py
    PYTHONPATH=src python3 scripts/memory_probe.py --scenario-index 3 \\
        --algos astar thetastar jps aco-informed-dijkstra
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA_DIR = ROOT / "Data"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pathfinding.algorithms import AStar, JPS, ThetaStar  # noqa: E402
from pathfinding.algorithms.aco import ACParams, AntColony  # noqa: E402
from pathfinding.algorithms.aco_informed import InformedAntColony  # noqa: E402
from pathfinding.benchmark import _peak_rss_mb, collect_environment  # noqa: E402
from pathfinding.grid import load_movingai_map  # noqa: E402
from pathfinding.scenario import load_scenarios  # noqa: E402

ALGO_NAMES = (
    "astar",
    "thetastar",
    "jps",
    "aco",
    "aco-informed-dijkstra",
    "aco-informed-octile",
)


def _make_algo(name: str, budget_ms: float, beta: float):
    if name == "astar":
        return AStar()
    if name == "thetastar":
        return ThetaStar()
    if name == "jps":
        return JPS()
    if name == "aco":
        return AntColony(ACParams(time_budget_ms=budget_ms))
    if name == "aco-informed-dijkstra":
        return InformedAntColony(
            ACParams(time_budget_ms=budget_ms, beta=beta),
            potential="dijkstra",
        )
    if name == "aco-informed-octile":
        return InformedAntColony(
            ACParams(time_budget_ms=budget_ms, beta=beta),
            potential="octile",
        )
    raise ValueError(f"Unknown algorithm: {name!r}")


def _child(algo: str, scen_path: Path, index: int, budget_ms: float, beta: float) -> int:
    scenarios = load_scenarios(scen_path)
    sc = scenarios[index]
    grid = load_movingai_map(DATA_DIR / sc.map_name)
    payload = {
        "peak_rss_mb": _peak_rss_mb(),
        "runtime_ms": None,
        "success": None,
        "cost": None,
        "expanded": None,
    }
    if algo != "__baseline__":
        res = _make_algo(algo, budget_ms, beta).solve(grid, sc.start, sc.goal)
        payload.update(
            {
                "peak_rss_mb": _peak_rss_mb(),
                "runtime_ms": res.runtime_ms,
                "success": res.success,
                "cost": res.cost if res.success else None,
                "expanded": res.expanded,
            }
        )
    print(json.dumps(payload))
    return 0


def _run_child(
    algo: str,
    scen_path: Path,
    index: int,
    budget_ms: float,
    beta: float,
) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child-algo",
        algo,
        "--child-scen",
        str(scen_path),
        "--child-index",
        str(index),
        "--child-budget-ms",
        str(budget_ms),
        "--child-beta",
        str(beta),
    ]
    out = subprocess.check_output(cmd, text=True, env=env)
    return json.loads(out.strip().splitlines()[-1])


def _median(values):
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


def cmd_run(args) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scen_files = sorted(DATA_DIR.glob("*.scen"))
    if args.maps:
        wanted = set(args.maps)
        scen_files = [p for p in scen_files if p.name.replace(".scen", "") in wanted
                      or Path(p.name).stem.replace(".map", "") in wanted]
    if not scen_files:
        print("[error] no scenario files found", file=sys.stderr)
        return 2

    rows = []
    for scen_path in scen_files:
        baseline = _run_child(
            "__baseline__", scen_path, args.scenario_index, args.budget_ms, args.beta
        )
        base_mb = baseline["peak_rss_mb"]
        for algo in args.algos:
            child = _run_child(
                algo, scen_path, args.scenario_index, args.budget_ms, args.beta
            )
            peak = child["peak_rss_mb"]
            rows.append(
                {
                    "scenario_file": scen_path.name,
                    "algorithm": algo,
                    "peak_rss_mb": peak,
                    "baseline_rss_mb": base_mb,
                    "added_peak_mb": (
                        round(max(0.0, peak - base_mb), 1)
                        if peak is not None and base_mb is not None
                        else None
                    ),
                    "runtime_ms": child["runtime_ms"],
                    "success": child["success"],
                    "cost": child["cost"],
                    "expanded": "" if child["expanded"] is None else child["expanded"],
                }
            )

    csv_path = out_dir / "memory_probe.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for algo in args.algos:
        subset = [r for r in rows if r["algorithm"] == algo]
        summary[algo] = {
            "n": len(subset),
            "median_peak_rss_mb": _median([r["peak_rss_mb"] for r in subset]),
            "median_added_peak_mb": _median([r["added_peak_mb"] for r in subset]),
            "median_runtime_ms": _median([r["runtime_ms"] for r in subset]),
        }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_dir / "env.json").write_text(
        json.dumps(collect_environment(), indent=2), encoding="utf-8"
    )

    print(
        f"{'algorithm':24s} {'n':>3s} {'peak_MiB':>10s} "
        f"{'added_MiB':>10s} {'med_ms':>10s}"
    )
    print("-" * 64)
    for algo in args.algos:
        s = summary[algo]
        print(
            f"{algo:24s} {s['n']:3d} "
            f"{(s['median_peak_rss_mb'] or 0.0):10.1f} "
            f"{(s['median_added_peak_mb'] or 0.0):10.1f} "
            f"{(s['median_runtime_ms'] or 0.0):10.1f}"
        )
    print(f"\nWritten: {csv_path}, {out_dir / 'summary.json'}, {out_dir / 'env.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Per-algorithm peak-memory probe")
    ap.add_argument("--scenario-index", type=int, default=0)
    ap.add_argument("--algos", nargs="+", default=list(ALGO_NAMES), choices=ALGO_NAMES)
    ap.add_argument("--maps", nargs="*", default=[])
    ap.add_argument("--budget-ms", type=float, default=500.0)
    ap.add_argument("--beta", type=float, default=8.0)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "memory"))
    ap.add_argument("--child-algo", help=argparse.SUPPRESS)
    ap.add_argument("--child-scen", help=argparse.SUPPRESS)
    ap.add_argument("--child-index", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--child-budget-ms", type=float, default=500.0, help=argparse.SUPPRESS)
    ap.add_argument("--child-beta", type=float, default=8.0, help=argparse.SUPPRESS)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.child_algo:
        return _child(
            args.child_algo,
            Path(args.child_scen),
            args.child_index,
            args.child_budget_ms,
            args.child_beta,
        )
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
