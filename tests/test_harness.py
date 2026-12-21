from __future__ import annotations

import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from pathfinding.algorithms.base import SearchAlgorithm
from pathfinding.benchmark import (
    BenchmarkConfig,
    _TimeoutError,
    benchmark,
    summarize,
    time_limit,
)
from pathfinding.scenario import Scenario


class _Fake(SearchAlgorithm):
    """Deterministic fake; set stochastic=True to exercise per-run seeding."""

    name = "fake"

    def __init__(self, *, stochastic: bool = False, path=None):
        super().__init__()
        self.stochastic = stochastic
        self.path = path

    def for_run(self, run: int) -> "_Fake":
        return _Fake(stochastic=True, path=self.path)

    def solve(self, grid, start, goal):
        path = self.path if self.path is not None else [start, goal]
        cost = 0.0
        for a, b in zip(path, path[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            cost += math.sqrt(2) if dx and dy else 1.0
        return self.make_result(success=True, path=path, cost=cost, expanded=1, generated=1)


def _case(tmp: str, body: str, *, size=2, start=(0, 0), goal=(1, 0), optimal=1.0):
    Path(tmp, "m.map").write_text(
        f"type octile\nheight {size}\nwidth {size}\nmap\n{body}",
        encoding="utf-8",
    )
    return Scenario(
        bucket=0,
        map_name="m.map",
        width=size,
        height=size,
        start=start,
        goal=goal,
        optimal_distance=optimal,
        index=0,
    )


class TestHarness(unittest.TestCase):
    def test_runs_only_stochastic(self):
        with tempfile.TemporaryDirectory() as tmp:
            sc = _case(tmp, "..\n..\n")
            cfg = BenchmarkConfig(
                scenarios=[sc], map_dir=Path(tmp), algorithms=[_Fake()], runs=3
            )
            self.assertEqual(len(benchmark(cfg)), 1)

            cfg.algorithms = [_Fake(stochastic=True)]
            self.assertEqual(len(benchmark(cfg)), 3)

    def test_seed_per_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            sc = _case(tmp, "..\n..\n")
            cfg = BenchmarkConfig(
                scenarios=[sc],
                map_dir=Path(tmp),
                algorithms=[_Fake(stochastic=True)],
                runs=4,
            )
            records = benchmark(cfg)
            self.assertEqual([r.seed for r in records], [0, 1, 2, 3])
            self.assertEqual([r.run for r in records], [0, 1, 2, 3])

    def test_csv_exports_run_and_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            sc = _case(tmp, "..\n..\n")
            out = Path(tmp) / "res.csv"
            cfg = BenchmarkConfig(
                scenarios=[sc],
                map_dir=Path(tmp),
                algorithms=[_Fake(stochastic=True)],
                runs=2,
                output=out,
            )
            benchmark(cfg)
            header = out.read_text(encoding="utf-8").splitlines()[0]
            for column in ("run", "seed", "valid", "timeout", "family"):
                self.assertIn(column, header)
            env_path = Path(tmp) / "env.json"
            self.assertTrue(env_path.is_file())
            env = json.loads(env_path.read_text(encoding="utf-8"))
            if sys.platform != "win32":
                self.assertIn("peak_rss_mb", env)

    def test_invalid_path_is_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            sc = _case(tmp, ".@\n..\n", start=(0, 0), goal=(1, 1), optimal=math.sqrt(2))
            cfg = BenchmarkConfig(
                scenarios=[sc],
                map_dir=Path(tmp),
                algorithms=[_Fake(path=[(0, 0), (1, 1)])],
                runs=1,
            )
            record = benchmark(cfg)[0]
            self.assertFalse(record.success)
            self.assertFalse(record.valid)
            self.assertFalse(record.timeout)

    def test_reference_falls_back_when_astar_unavailable(self):
        class _NoAStar:
            def __init__(self):
                raise NotImplementedError

        with tempfile.TemporaryDirectory() as tmp:
            sc = _case(tmp, "..\n..\n", optimal=1.0)
            cfg = BenchmarkConfig(
                scenarios=[sc], map_dir=Path(tmp), algorithms=[_Fake()], runs=1
            )
            with patch("pathfinding.benchmark.AStar", _NoAStar):
                record = benchmark(cfg)[0]
            self.assertAlmostEqual(record.reference_cost, 1.0)
            self.assertEqual(record.extra["reference_source"], "scen")

    def test_summarize_per_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            sc = _case(tmp, "..\n..\n")
            cfg = BenchmarkConfig(
                scenarios=[sc], map_dir=Path(tmp), algorithms=[_Fake()], runs=1
            )
            stats = summarize(benchmark(cfg), group_by="family")
            self.assertIn(("fake", "room"), stats)

    def test_time_limit_raises(self):
        with self.assertRaises(_TimeoutError):
            with time_limit(0.05):
                time.sleep(0.3)


if __name__ == "__main__":
    unittest.main()
