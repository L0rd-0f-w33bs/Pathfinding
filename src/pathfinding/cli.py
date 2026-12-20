"""Command line interface.

Examples:
    PYTHONPATH=src python -m pathfinding.cli verify --data-dir Data
    PYTHONPATH=src python -m pathfinding.cli run --algo astar --scen Data/8room_000.map.scen --limit 3
    PYTHONPATH=src python -m pathfinding.cli bench --algo astar thetastar --out results/baseline.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pathfinding.algorithms import ALGORITHMS, make_algorithm
from pathfinding.grid import load_movingai_map
from pathfinding.scenario import group_by_map, load_scenarios


def _iter_scen_files(data_dir: Path):
    return sorted(p for p in data_dir.glob("*.scen"))


def _fmt_expanded(value: int | None, width: int = 7) -> str:
    """Format the expanded metric; ACO has no such metric (report n/a)."""
    return f"{'n/a':>{width}s}" if value is None else f"{value:{width}d}"


def _fmt_median_expanded(value: float | None) -> str:
    if value is None:
        return f"{'n/a':>9s}"
    return f"{value:9.1f}"


def cmd_verify(args: argparse.Namespace) -> int:
    """Check data integrity: maps, scenarios, endpoints, duplicate buckets."""
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"[error] directory not found: {data_dir}", file=sys.stderr)
        return 2

    total_scen = 0
    problems: list[str] = []
    map_cache: dict = {}

    print(f"{'scenario file':30s} {'scen':>5s} {'map':>10s} {'dup buckets':>13s}  check")
    print("-" * 78)
    for scen_path in _iter_scen_files(data_dir):
        scenarios = load_scenarios(scen_path)
        total_scen += len(scenarios)
        by_map = group_by_map(scenarios)
        dups = 0
        for map_name, scens in by_map.items():
            map_path = data_dir / map_name
            if not map_path.is_file():
                problems.append(f"{scen_path.name}: missing map {map_name}")
                continue
            grid = map_cache.get(map_name)
            if grid is None:
                grid = load_movingai_map(map_path)
                map_cache[map_name] = grid

            buckets: dict[int, int] = {}
            for sc in scens:
                buckets[sc.bucket] = buckets.get(sc.bucket, 0) + 1
                try:
                    sc.validate(grid=grid)
                except ValueError as exc:
                    problems.append(str(exc))
            dups += sum(1 for v in buckets.values() if v > 1)

        status = "OK" if not problems else "HAS ERRORS"
        print(
            f"{scen_path.name:30s} {len(scenarios):5d} {len(by_map):10d} {dups:13d}  {status}"
        )

    print("-" * 78)
    dims = ",".join(sorted({f"{g.width}x{g.height}" for g in map_cache.values()})) or "n/a"
    print(f"Total scenarios: {total_scen} | maps: {len(map_cache)} | sizes: {dims}")
    if problems:
        print("\nProblems found:")
        for p in problems[:20]:
            print(f"  - {p}")
        if len(problems) > 20:
            print(f"  ... and {len(problems) - 20} more")
        return 1
    print("All scenarios valid (endpoints walkable, sizes match maps).")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Run one algorithm on one .scen file to exercise the pipeline."""
    data_dir = Path(args.data_dir)
    scenarios = load_scenarios(args.scen)
    by_map = group_by_map(scenarios)

    algo = make_algorithm(args.algo)
    print(f"Algorithm: {algo.name} | scenario file: {args.scen} | limit: {args.limit or 'all'}")

    for map_name, scens in by_map.items():
        grid = load_movingai_map(data_dir / map_name)
        for sc in scens[: args.limit or None]:
            try:
                res = algo.solve(grid, sc.start, sc.goal)
            except NotImplementedError as exc:
                print(f"  [SKELETON] {exc}")
                return 3
            ref = f" ref={sc.optimal_distance:.5f}"
            if res.success:
                gap = (res.cost - sc.optimal_distance) / sc.optimal_distance
                print(
                    f"  {sc.label:34s} cost={res.cost:10.5f}{ref} "
                    f"gap={gap:+.4f} t={res.runtime_ms:8.3f}ms "
                    f"exp={_fmt_expanded(res.expanded)} path={res.path_len}"
                )
            else:
                print(
                    f"  {sc.label:34s} FAILED{ref} t={res.runtime_ms:.3f}ms "
                    f"exp={_fmt_expanded(res.expanded)}"
                )
    return 0


def _load_bench_scenarios(args, data_dir: Path):
    """Return (scenarios, map_dir) for --scen, --split tune, or all test files."""
    if args.scen:
        scenarios = []
        for name in args.scen:
            path = Path(name)
            if not path.is_file():
                path = data_dir / name
            scenarios.extend(load_scenarios(path))
        return scenarios, data_dir

    if args.split == "tune":
        tune_dir = data_dir / "tune_data" if (data_dir / "tune_data").is_dir() else data_dir
        scen_path = tune_dir / "sample.scen"
        if not scen_path.is_file():
            print(f"[error] tune sample not found: {scen_path}", file=sys.stderr)
            return None, None
        return load_scenarios(scen_path), tune_dir

    scenarios = []
    for path in _iter_scen_files(data_dir):
        scenarios.extend(load_scenarios(path))
    return scenarios, data_dir


def cmd_bench(args: argparse.Namespace) -> int:
    from pathfinding.algorithms import AStar, AntColony, ThetaStar
    from pathfinding.algorithms.aco import ACParams
    from pathfinding.benchmark import BenchmarkConfig, benchmark, summarize

    data_dir = Path(args.data_dir)
    scenarios, map_dir = _load_bench_scenarios(args, data_dir)
    if scenarios is None:
        return 2
    if not scenarios:
        print(f"[error] no scenarios under {map_dir}", file=sys.stderr)
        return 2

    algs = []
    for name in args.algo:
        if name == "astar":
            algs.append(AStar())
        elif name == "thetastar":
            algs.append(ThetaStar())
        elif name == "aco":
            algs.append(AntColony(ACParams(time_budget_ms=args.time_budget_ms)))
        else:
            algs.append(make_algorithm(name))

    try:
        records = benchmark(
            BenchmarkConfig(
                scenarios=scenarios,
                map_dir=map_dir,
                algorithms=algs,
                runs=args.runs,
                output=Path(args.out) if args.out else None,
                time_budget_ms=args.time_budget_ms,
            )
        )
    except NotImplementedError as exc:
        print(f"[SKELETON] benchmark not available yet: {exc}")
        return 3

    stats = summarize(records, group_by=args.group_by)
    print(
        f"{'algo':12s} {'group':10s} {'n':>5s} {'succ%':>7s} "
        f"{'med_t(ms)':>10s} {'med_gap':>9s} {'med_exp':>9s} {'to%':>6s}"
    )
    for key in sorted(stats, key=lambda k: str(k)):
        s = stats[key]
        if isinstance(key, tuple):
            algo, group = key
        else:
            algo, group = key, "-"
        print(
            f"{algo:12s} {group:10s} {s['n']:5.0f} {s['success_rate']:7.2f} "
            f"{s['median_runtime_ms']:10.3f} {s['median_gap']:9.4f} "
            f"{_fmt_median_expanded(s['median_expanded'])} {s['timeout_rate']:6.1f}"
        )

    if args.out:
        print(f"\nWritten: {args.out} (+ env.json)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pathfinding",
        description="Benchmark A*, Theta*, JPS and ACO on MovingAI grids.",
    )

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data-dir", default="Data", help="directory containing .map/.scen (default: Data)"
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser(
        "verify", parents=[common], help="check data integrity"
    )
    p_verify.set_defaults(func=cmd_verify)

    p_run = sub.add_parser(
        "run", parents=[common], help="run one algorithm on one .scen file"
    )
    p_run.add_argument("--algo", required=True, choices=sorted(ALGORITHMS))
    p_run.add_argument("--scen", required=True, help="path to a .scen file")
    p_run.add_argument("--limit", type=int, default=0, help="limit number of scenarios")
    p_run.set_defaults(func=cmd_run)

    p_bench = sub.add_parser(
        "bench", parents=[common], help="benchmark several algorithms, write CSV"
    )
    p_bench.add_argument("--algo", nargs="+", required=True, choices=sorted(ALGORITHMS))
    p_bench.add_argument("--scen", nargs="*", help=".scen filenames or paths (default: all)")
    p_bench.add_argument("--runs", type=int, default=1, help="runs per instance (ACO: 30)")
    p_bench.add_argument("--out", help="output CSV path (env.json is written next to it)")
    p_bench.add_argument(
        "--split",
        choices=["test", "tune"],
        default="test",
        help="test = Data/*.scen; tune = Data/tune_data/sample.scen (ACO only)",
    )
    p_bench.add_argument(
        "--group-by",
        choices=["family", "map", "algo"],
        default="family",
        help="summary grouping (default: family)",
    )
    p_bench.add_argument(
        "--time-budget-ms",
        type=float,
        default=None,
        help="ACO soft budget per run; the harness also enforces +5s hard timeout",
    )
    p_bench.set_defaults(func=cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
