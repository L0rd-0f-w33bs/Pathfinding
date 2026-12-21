"""Benchmark runner: run algorithms over a scenario set and export CSV.

Harness guarantees (PLAN B1-B12, B6 excluded):
    B1  ``runs`` applies to stochastic algorithms only.
    B2  the A* baseline is always computed (fallback: the .scen optimum).
    B3  CSV rows carry run/seed/bucket/family/valid/timeout.
    B7  every stochastic run gets a different seed (``algo.for_run``).
    B8  every returned path is validated independently.
    B9  ``summarize`` can group per family or per map.
    B11 an ``env.json`` snapshot is written next to the CSV.
    B12 a hard per-run timeout prevents a stochastic run from hanging.
"""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import signal
import statistics
import subprocess
import sys
import threading
import time
import _thread
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from pathfinding.algorithms import AStar, SearchAlgorithm
from pathfinding.grid import load_movingai_map
from pathfinding.metrics import BenchmarkRecord, optimality_gap
from pathfinding.scenario import Scenario, group_by_map
from pathfinding.validation import validate_result

_INF = float("inf")
_NAN = float("nan")
ROOT = Path(__file__).resolve().parents[2]


@dataclass
class BenchmarkConfig:
    scenarios: Sequence[Scenario]
    map_dir: Path
    algorithms: Sequence[SearchAlgorithm]
    runs: int = 1
    output: Path | None = None
    time_budget_ms: float | None = None
    env: dict | None = None


class _TimeoutError(TimeoutError):
    """Raised by the benchmark hard timeout."""


@contextmanager
def time_limit(seconds: float | None):
    """Raise ``_TimeoutError`` after ``seconds``.

    POSIX uses ``SIGALRM``. On platforms without it (Windows) a watchdog
    thread calls ``_thread.interrupt_main``; this interrupts pure-Python
    search loops and the resulting ``KeyboardInterrupt`` is converted to
    ``_TimeoutError``. A user Ctrl-C is re-raised unchanged.
    """
    if seconds is None or seconds <= 0:
        yield
        return

    if hasattr(signal, "SIGALRM"):
        def _handler(_signum, _frame):
            raise _TimeoutError(f"benchmark hard timeout after {seconds:.3f}s")

        old = signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old)
        return

    expired = False

    def _interrupt():
        nonlocal expired
        expired = True
        _thread.interrupt_main()

    watchdog = threading.Timer(seconds, _interrupt)
    watchdog.daemon = True
    watchdog.start()
    try:
        yield
    except KeyboardInterrupt as exc:
        if expired:
            raise _TimeoutError(
                f"benchmark hard timeout after {seconds:.3f}s"
            ) from exc
        raise
    finally:
        watchdog.cancel()


def map_family(name: str) -> str:
    """Map family used for per-family summaries and the No Free Lunch claim."""
    return "maze" if "maze" in name.lower() else "room"


def _reports_expanded(algorithm: str) -> bool:
    """Whether ``algorithm`` has a meaningful node-expansion metric.

    ACO variants report "n/a" (README sections 7.4 and 8); A*/Theta*/JPS report
    the number of popped-and-expanded nodes.
    """
    return not algorithm.startswith("aco")


def _median(values: Sequence[float]) -> float:
    vals = [v for v in values if v == v]  # drop NaN
    return statistics.median(vals) if vals else _NAN


def _baseline_reference(grid, sc: Scenario, cache: dict) -> tuple[float, str]:
    """Canonical A* cost, with the .scen optimum as a safe fallback."""
    key = sc.key
    if key in cache:
        return cache[key]
    try:
        res = AStar().solve(grid, sc.start, sc.goal)
        if res.success:
            cache[key] = (res.cost, "astar")
        else:
            cache[key] = (sc.optimal_distance, "scen")
    except NotImplementedError:
        # A* core not implemented yet: .scen was verified as its optimum.
        cache[key] = (sc.optimal_distance, "scen")
    return cache[key]


def _seed_of(algo: SearchAlgorithm, run: int) -> int | None:
    if not algo.stochastic:
        return None
    params = getattr(algo, "params", None)
    seed = getattr(params, "seed", None)
    return run if seed is None else int(seed)


def _record(
    *,
    algorithm: str,
    sc: Scenario,
    success: bool,
    cost: float,
    reference: float,
    gap: float,
    runtime_ms: float,
    expanded: int | None,
    evaluations: int,
    path_len: int,
    run: int,
    seed: int | None,
    valid: bool,
    timeout: bool,
    los_calls: int = 0,
    extra: dict | None = None,
) -> BenchmarkRecord:
    return BenchmarkRecord(
        algorithm=algorithm,
        map_name=sc.map_name,
        scenario_index=sc.index,
        start=sc.start,
        goal=sc.goal,
        success=success,
        cost=cost,
        reference_cost=reference,
        gap=gap,
        runtime_ms=runtime_ms,
        expanded=expanded,
        evaluations=evaluations,
        path_len=path_len,
        family=map_family(sc.map_name),
        run=run,
        seed=seed,
        bucket=sc.bucket,
        valid=valid,
        timeout=timeout,
        los_calls=los_calls,
        extra=dict(extra or {}),
    )


def benchmark(config: BenchmarkConfig) -> list[BenchmarkRecord]:
    """Run every (algorithm x scenario x run) combination and return records."""
    by_map = group_by_map(config.scenarios)
    grid_cache: dict[str, object] = {}
    baseline_cache: dict[tuple, tuple[float, str]] = {}
    records: list[BenchmarkRecord] = []

    for map_name, scens in by_map.items():
        grid = grid_cache.get(map_name)
        if grid is None:
            grid = load_movingai_map(config.map_dir / map_name)
            grid_cache[map_name] = grid

        for sc in scens:
            reference, reference_source = _baseline_reference(grid, sc, baseline_cache)

            for algo in config.algorithms:
                n_runs = config.runs if algo.stochastic else 1
                for run in range(n_runs):
                    algo_run = algo.for_run(run) if algo.stochastic else algo
                    seed = _seed_of(algo_run, run)

                    # B12: hard safety net around each stochastic run.
                    hard_timeout = None
                    if algo.stochastic and config.time_budget_ms:
                        hard_timeout = config.time_budget_ms / 1000.0 + 5.0

                    started = time.perf_counter()
                    timed_out = False
                    result = None
                    try:
                        with time_limit(hard_timeout):
                            result = algo_run.solve(grid, sc.start, sc.goal)
                    except _TimeoutError:
                        timed_out = True
                    elapsed_ms = (time.perf_counter() - started) * 1000.0

                    if timed_out or result is None:
                        expanded = 0 if _reports_expanded(algo.name) else None
                        records.append(
                            _record(
                                algorithm=algo.name,
                                sc=sc,
                                success=False,
                                cost=_INF,
                                reference=reference,
                                gap=_NAN,
                                runtime_ms=elapsed_ms,
                                expanded=expanded,
                                evaluations=0,
                                path_len=0,
                                run=run,
                                seed=seed,
                                valid=False,
                                timeout=True,
                                extra={"reference_source": reference_source},
                            )
                        )
                        continue

                    name = result.algorithm or algo.name
                    valid, reason, _recomputed = validate_result(
                        grid,
                        result,
                        algorithm=name,
                        start=sc.start,
                        goal=sc.goal,
                        allow_corner_cutting=algo.allow_corner_cutting,
                    )
                    success = bool(result.success and valid)
                    cost = result.cost if success else _INF
                    if success and reference is not None:
                        gap = (
                            optimality_gap(cost, reference)
                            if reference > 0
                            else (0.0 if cost == 0 else _NAN)
                        )
                    else:
                        gap = _NAN

                    extra = {
                        "reference_source": reference_source,
                        "valid_reason": reason if not valid else "",
                    }
                    expanded = result.expanded if _reports_expanded(name) else None
                    records.append(
                        _record(
                            algorithm=name,
                            sc=sc,
                            success=success,
                            cost=cost,
                            reference=reference,
                            gap=gap,
                            runtime_ms=result.runtime_ms or elapsed_ms,
                            expanded=expanded,
                            evaluations=result.evaluations,
                            path_len=result.path_len,
                            run=run,
                            seed=seed,
                            valid=valid,
                            timeout=False,
                            los_calls=int(result.extra.get("los_calls", 0)),
                            extra=extra,
                        )
                    )

    if config.output:
        write_csv(records, config.output)
        write_env(config.output.parent / "env.json", config.env or collect_environment(), config)
    return records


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


def summarize(
    records: Sequence[BenchmarkRecord],
    *,
    group_by: str | None = None,
) -> dict:
    """Aggregate success/runtime/gap/expanded.

    ``group_by``:
        None or "algo"  -> key is the algorithm name
        "family"        -> key is (algorithm, "room"|"maze")
        "map"           -> key is (algorithm, map_name)

    ``median_expanded`` is ``None`` (reported as "n/a") for ACO variants,
    which have no node-expansion metric.
    """
    groups: dict = {}
    for r in records:
        if group_by == "family":
            key = (r.algorithm, r.family or map_family(r.map_name))
        elif group_by == "map":
            key = (r.algorithm, r.map_name)
        else:
            key = r.algorithm
        groups.setdefault(key, []).append(r)

    out: dict = {}
    for key, rs in groups.items():
        ok = [r for r in rs if r.success]
        expanded_values = [r.expanded for r in rs if r.expanded is not None]
        out[key] = {
            "n": len(rs),
            "success_rate": 100.0 * len(ok) / len(rs) if rs else 0.0,
            "timeout_rate": 100.0 * sum(1 for r in rs if r.timeout) / len(rs) if rs else 0.0,
            "median_runtime_ms": _median([r.runtime_ms for r in rs]),
            "median_cost": _median([r.cost for r in ok]),
            "median_gap": _median([r.gap for r in ok]),
            "median_expanded": (
                _median(expanded_values) if expanded_values else None
            ),
        }
    return out


def collect_environment() -> dict:
    """Hardware/software snapshot for the report (README section 9.7)."""
    env = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cwd": str(Path.cwd()),
    }
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            first = fh.readline()
        env["ram_gb"] = round(int(first.split()[1]) / 1024 / 1024, 1)
    except (OSError, ValueError, IndexError):
        pass
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        for line in cpuinfo.splitlines():
            if line.lower().startswith("model name"):
                env["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        env["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        env["git_commit"] = None
    peak_rss_mb = _peak_rss_mb()
    if peak_rss_mb is not None:
        env["peak_rss_mb"] = peak_rss_mb
    return env


def _peak_rss_mb() -> float | None:
    """Peak resident set size of the current process, if the OS exposes it."""
    try:
        import resource
    except ImportError:  # Windows: no resource module in the stdlib.
        return None
    try:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (OSError, ValueError):
        return None
    # Linux/macOS report bytes or KiB depending on the platform.
    if sys.platform == "darwin":
        return round(rss / (1024.0 * 1024.0), 1)
    return round(rss / 1024.0, 1)


def write_env(path: str | Path, env: dict, config: BenchmarkConfig) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(env)
    # Refresh at write time so scripts that captured ``env`` before running
    # still record the peak after all solves.
    peak_rss_mb = _peak_rss_mb()
    if peak_rss_mb is not None:
        payload["peak_rss_mb"] = peak_rss_mb
    payload["benchmark"] = {
        "scenarios": len(config.scenarios),
        "runs": config.runs,
        "time_budget_ms": config.time_budget_ms,
        "algorithms": [
            {
                "name": a.name,
                "stochastic": a.stochastic,
                "params": repr(getattr(a, "params", None)),
            }
            for a in config.algorithms
        ],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
