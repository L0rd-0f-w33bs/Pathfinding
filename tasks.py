#!/usr/bin/env python3
"""Stdlib task runner - the single build/test/benchmark entry point.

Run from the repository root:

    python3 tasks.py help
    python3 tasks.py test
    python3 tasks.py verify
    python3 tasks.py run --algo astar --scen Data/8room_000.map.scen --limit 3
    python3 tasks.py bench --algos astar thetastar --runs 1 --out results/b.csv
    python3 tasks.py reproduce

No installation needed: the runner adds ``src/`` to PYTHONPATH itself.
``Makefile`` is a thin wrapper around this script.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
ENV = {**os.environ, "PYTHONPATH": str(SRC)}

TARGETS = """\
  help        Show this help
  test        Run the full unit test suite (unittest)
  verify      Check Data/ integrity (.map + .scen)
  reproduce   verify + test (minimum reproducibility check before submission)
  run         Run one algorithm on one .scen file
  bench       Benchmark several algorithms and write CSV
  install     pip install -e .
  package     Build wheel + sdist into dist/
  clean       Remove caches and build artifacts
"""


def _run(cmd: list[str]) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT, env=ENV)


def cmd_test(_args) -> int:
    return _run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-v"]
    )


def cmd_verify(_args) -> int:
    return _run(
        [sys.executable, "-m", "pathfinding.cli", "verify", "--data-dir", "Data"]
    )


def cmd_reproduce(_args) -> int:
    for step in (cmd_verify, cmd_test):
        code = step(None)
        if code != 0:
            print(f"\n[FAIL] step {step.__name__} returned {code}", file=sys.stderr)
            return code
    print("\nAll green: data valid, tests pass. Algorithm core status: see README section 6.")
    return 0


def cmd_run(args) -> int:
    return _run(
        [
            sys.executable,
            "-m",
            "pathfinding.cli",
            "run",
            "--algo",
            args.algo,
            "--scen",
            args.scen,
            "--limit",
            str(args.limit),
        ]
    )


def cmd_bench(args) -> int:
    return _run(
        [
            sys.executable,
            "-m",
            "pathfinding.cli",
            "bench",
            "--algo",
            *args.algos,
            "--runs",
            str(args.runs),
            "--out",
            args.out,
        ]
    )


def cmd_install(_args) -> int:
    return _run([sys.executable, "-m", "pip", "install", "-e", "."])


def cmd_package(_args) -> int:
    code = _run([sys.executable, "-m", "pip", "install", "--quiet", "build"])
    if code != 0:
        return code
    return _run([sys.executable, "-m", "build"])


def cmd_clean(_args) -> int:
    removed = 0
    for path in ROOT.rglob("__pycache__"):
        if ".git" in path.parts:
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed += 1
    for pattern in ("build", "dist", "*.egg-info", "src/*.egg-info",
                    ".pytest_cache", ".mypy_cache"):
        for path in ROOT.glob(pattern):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
    print(f"Cleaned up ({removed} __pycache__ directories).")
    return 0


def cmd_help(_args) -> int:
    print("Pathfinding - task runner\n")
    print(TARGETS)
    print("Examples:")
    print("  python3 tasks.py run --algo astar --scen Data/8room_000.map.scen --limit 3")
    print('  python3 tasks.py bench --algos astar thetastar --runs 1 --out results/b.csv')
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tasks.py", description="Build/test runner")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("help").set_defaults(func=cmd_help)
    sub.add_parser("test").set_defaults(func=cmd_test)
    sub.add_parser("verify").set_defaults(func=cmd_verify)
    sub.add_parser("reproduce").set_defaults(func=cmd_reproduce)
    sub.add_parser("install").set_defaults(func=cmd_install)
    sub.add_parser("package").set_defaults(func=cmd_package)
    sub.add_parser("clean").set_defaults(func=cmd_clean)

    p_run = sub.add_parser("run")
    p_run.add_argument("--algo", default=os.environ.get("ALGO", "astar"))
    p_run.add_argument("--scen", default=os.environ.get("SCEN", "Data/8room_000.map.scen"))
    p_run.add_argument("--limit", type=int, default=int(os.environ.get("LIMIT", "0")))
    p_run.set_defaults(func=cmd_run)

    p_bench = sub.add_parser("bench")
    p_bench.add_argument(
        "--algos", nargs="+", default=os.environ.get("ALGOS", "astar").split()
    )
    p_bench.add_argument("--runs", type=int, default=int(os.environ.get("RUNS", "1")))
    p_bench.add_argument("--out", default=os.environ.get("OUT", "results/benchmark.csv"))
    p_bench.set_defaults(func=cmd_bench)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
