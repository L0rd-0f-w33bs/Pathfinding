"""ACO experiments for the Topic 4 benchmark (owner: member C).

Three sub-commands, all writing under ``results/aco/`` (gitignored; copy the
final CSV to ``results/final/`` before submitting):

    main    benchmark the ACO variants on a map subset with the shared harness
    sweep   one-at-a-time parameter sensitivity on the TUNE split
    curves  convergence traces (best-so-far per iteration) for the report

Examples
--------
    PYTHONPATH=src python scripts/aco_experiments.py main \\
        --maps 8room_000 maze512-8-0 --runs 30 --budget-ms 500

    PYTHONPATH=src python scripts/aco_experiments.py sweep \\
        --param beta --values 0 1 2.5 5 8 --runs 10 --budget-ms 300

    PYTHONPATH=src python scripts/aco_experiments.py curves \\
        --map 16room_000 --scenario 0 --runs 10 --budget-ms 500

The scripts never modify ``Data/``; the TUNE split is
``Data/tune_data/sample.scen`` (the full tune maps/scenario files in that
folder are the source pool, not the split).
``main`` goes through ``pathfinding.benchmark`` so every path is re-validated
independently and the CSV/env.json format matches the other algorithms.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathfinding.algorithms import AStar  # noqa: E402
from pathfinding.algorithms.aco import ACParams, AntColony  # noqa: E402
from pathfinding.algorithms.aco_informed import InformedAntColony  # noqa: E402
from pathfinding.benchmark import (  # noqa: E402
    BenchmarkConfig,
    benchmark,
    collect_environment,
    summarize,
)
from pathfinding.grid import load_movingai_map  # noqa: E402
from pathfinding.scenario import load_scenarios  # noqa: E402

DATA = ROOT / "Data"
RESULTS = ROOT / "results" / "aco"

VARIANTS = {
    "aco": lambda p: AntColony(p),
    "aco-informed-octile": lambda p: InformedAntColony(p, potential="octile"),
    "aco-informed-dijkstra": lambda p: InformedAntColony(p, potential="dijkstra"),
}


# --------------------------------------------------------------------- helpers
def _median(values):
    vals = [v for v in values if v == v]
    return statistics.median(vals) if vals else float("nan")


def _iqr(values):
    vals = sorted(v for v in values if v == v)
    if len(vals) < 4:
        return float("nan")
    q1, _, q3 = statistics.quantiles(vals, n=4, method="inclusive")
    return q3 - q1


def _fmt(x, nd=3):
    return "nan" if x != x else f"{x:.{nd}f}"


def _load_scenarios(maps, split):
    """Return scenarios for the requested maps, honouring the TUNE split."""
    folder = DATA / "tune_data" if split == "tune" else DATA
    wanted = set(maps) if maps else None
    if split == "tune":
        # The TUNE split is the seeded sample, not every source file in the
        # tune_data folder (which still contains the full scenario pools).
        sample = folder / "sample.scen"
        if not sample.is_file():
            return [], folder
        scenarios = load_scenarios(sample)
    else:
        scenarios = []
        for scen_path in sorted(folder.glob("*.scen")):
            scenarios.extend(load_scenarios(scen_path))
    if wanted:
        scenarios = [s for s in scenarios if Path(s.map_name).stem in wanted]
    return scenarios, folder


def _print_table(rows, headers):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for row in rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)))


# ------------------------------------------------------------------------ main
def cmd_main(args) -> int:
    scenarios, map_dir = _load_scenarios(args.maps, args.split)
    if not scenarios:
        print(f"[error] no scenarios for maps={args.maps}", file=sys.stderr)
        return 2

    params = ACParams(
        n_ants=args.n_ants,
        alpha=args.alpha,
        beta=args.beta,
        rho=args.rho,
        max_iterations=args.max_iterations,
        time_budget_ms=args.budget_ms,
    )
    algorithms = []
    for name in args.algos:
        if name not in VARIANTS:
            print(f"[error] unknown variant {name!r}; choose from {sorted(VARIANTS)}",
                  file=sys.stderr)
            return 2
        algorithms.append(VARIANTS[name](params))

    out = Path(args.out) if args.out else RESULTS / "main.csv"
    print(f"scenarios={len(scenarios)} runs={args.runs} budget={args.budget_ms}ms "
          f"params={params}")
    print(f"algorithms={[a.name for a in algorithms]}")

    records = benchmark(
        BenchmarkConfig(
            scenarios=scenarios,
            map_dir=map_dir,
            algorithms=algorithms,
            runs=args.runs,
            output=out,
            time_budget_ms=args.budget_ms,
            env=collect_environment(),
        )
    )

    groups: dict = {}
    for rec in records:
        groups.setdefault((rec.algorithm, rec.family), []).append(rec)

    rows = []
    for (algo, family), recs in sorted(groups.items()):
        ok = [r for r in recs if r.success]
        gaps = [r.gap for r in ok]
        rows.append([
            algo,
            family,
            len(recs),
            f"{100.0 * len(ok) / len(recs):.1f}",
            _fmt(_median([r.cost for r in ok]), 2),
            _fmt(_median(gaps), 4),
            _fmt(_iqr(gaps), 4),
            _fmt(_median([r.runtime_ms for r in recs]), 1),
            _fmt(_median([r.evaluations for r in recs]), 0),
            _fmt(100.0 * sum(r.timeout for r in recs) / len(recs), 1),
        ])
    _print_table(
        rows,
        ["algo", "family", "n", "succ%", "med_cost", "med_gap", "iqr_gap",
         "med_ms", "med_evals", "timeout%"],
    )
    print(f"\nWritten: {out} (+ env.json)")
    print("Note: gap reference is the A* baseline (verified == .scen optimum "
          "on 70/70 scenarios); see env.json/reference_source.")
    return 0


# ----------------------------------------------------------------------- sweep
def cmd_sweep(args) -> int:
    scenarios, map_dir = _load_scenarios(args.maps, "tune")
    if not scenarios:
        print("[error] no TUNE scenarios found", file=sys.stderr)
        return 2

    base = dict(
        n_ants=args.n_ants,
        alpha=args.alpha,
        beta=args.beta,
        rho=args.rho,
        max_iterations=args.max_iterations,
        time_budget_ms=args.budget_ms,
    )
    if args.param not in base:
        print(f"[error] --param must be one of {sorted(base)}", file=sys.stderr)
        return 2

    variants = args.algos
    grids: dict[str, object] = {}
    rows = []
    for value in args.values:
        # ``--values`` is parsed as float for every parameter; n_ants must be
        # an int or ``range(n_ants)`` would raise inside ``solve``.
        typed = int(round(value)) if args.param == "n_ants" else value
        params = replace(ACParams(**base), **{args.param: typed})
        for variant in variants:
            algo = VARIANTS[variant](params)
            gaps_all, succ, runtimes, evals = [], 0, [], []
            for sc in scenarios:
                grid = grids.get(sc.map_name)
                if grid is None:
                    grid = load_movingai_map(map_dir / sc.map_name)
                    grids[sc.map_name] = grid
                for run in range(args.runs):
                    inst = algo.for_run(run)
                    res = inst.solve(grid, sc.start, sc.goal)
                    runtimes.append(res.runtime_ms)
                    evals.append(res.evaluations)
                    if res.success:
                        succ += 1
                        opt = sc.optimal_distance
                        # start == goal scenarios have opt == 0: no gap to report.
                        gaps_all.append(
                            (res.cost - opt) / opt if opt > 0 else 0.0
                        )
            total = args.runs * len(scenarios)
            rows.append([
                variant,
                f"{args.param}={value:g}",
                total,
                f"{100.0 * succ / total:.1f}",
                _fmt(_median(gaps_all), 4),
                _fmt(_iqr(gaps_all), 4),
                _fmt(_median(runtimes), 1),
                _fmt(_median(evals), 0),
            ])
    _print_table(
        rows,
        ["variant", "config", "n", "succ%", "med_gap", "iqr_gap", "med_ms", "med_evals"],
    )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            fh.write("variant,config,n,succ_pct,med_gap,iqr_gap,med_ms,med_evals\n")
            for row in rows:
                fh.write(",".join(str(v) for v in row) + "\n")
        print(f"\nWritten: {out}")
    return 0


# ---------------------------------------------------------------------- curves
def cmd_curves(args) -> int:
    scen_path = DATA / f"{args.map}.map.scen"
    grid = load_movingai_map(DATA / f"{args.map}.map")
    scenarios = load_scenarios(scen_path)
    sc = scenarios[args.scenario]

    params = ACParams(
        n_ants=args.n_ants,
        alpha=args.alpha,
        beta=args.beta,
        rho=args.rho,
        max_iterations=args.max_iterations,
        time_budget_ms=args.budget_ms,
    )
    payload = {
        "map": args.map,
        "scenario_index": args.scenario,
        "optimal": sc.optimal_distance,
        "params": params.__dict__,
        "runs": {},
    }
    for variant in args.algos:
        traces = []
        for run in range(args.runs):
            inst = VARIANTS[variant](params).for_run(run)
            res = inst.solve(grid, sc.start, sc.goal)
            traces.append({
                "success": res.success,
                "cost": res.cost if res.success else None,
                "iterations": res.extra.get("iterations", 0),
                "history": [None if v == float("inf") else v
                            for v in res.extra.get("history", [])],
            })
        payload["runs"][variant] = traces
        finals = [t["cost"] for t in traces if t["cost"] is not None]
        print(f"{variant:24s} success={len(finals)}/{args.runs} "
              f"median_gap={_fmt(_median([(c - sc.optimal_distance) / sc.optimal_distance for c in finals]), 4)}")

    out = Path(args.out) if args.out else RESULTS / f"curves_{args.map}_{args.scenario}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"Written: {out}")
    return 0


# ------------------------------------------------------------------------ cli
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--maps", nargs="*", default=[], help="map stems (default: all)")
        p.add_argument("--runs", type=int, default=30)
        p.add_argument("--budget-ms", type=float, default=500.0)
        p.add_argument("--n-ants", type=int, default=30)
        p.add_argument("--alpha", type=float, default=1.0)
        p.add_argument("--beta", type=float, default=2.5)
        p.add_argument("--rho", type=float, default=0.1)
        p.add_argument("--max-iterations", type=int, default=200)
        p.add_argument("--out", default=None)

    p_main = sub.add_parser("main", help="benchmark ACO variants with the shared harness")
    common(p_main)
    p_main.add_argument("--algos", nargs="+", default=["aco", "aco-informed-dijkstra"])
    p_main.add_argument("--split", choices=["test", "tune"], default="test")
    p_main.set_defaults(func=cmd_main)

    p_sweep = sub.add_parser("sweep", help="one-at-a-time sensitivity on the TUNE split")
    common(p_sweep)
    p_sweep.add_argument("--param", required=True,
                         choices=["alpha", "beta", "rho", "n_ants"])
    p_sweep.add_argument("--values", nargs="+", required=True, type=float)
    p_sweep.add_argument("--algos", nargs="+", default=["aco-informed-dijkstra"])
    p_sweep.set_defaults(func=cmd_sweep)

    p_curves = sub.add_parser("curves", help="convergence traces for one scenario")
    common(p_curves)
    p_curves.add_argument("--map", required=True)
    p_curves.add_argument("--scenario", type=int, default=0)
    p_curves.add_argument("--algos", nargs="+", default=["aco", "aco-informed-dijkstra"])
    p_curves.set_defaults(func=cmd_curves)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
