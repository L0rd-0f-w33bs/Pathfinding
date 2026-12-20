from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from pathfinding.metrics import (
    BenchmarkRecord,
    MetricSummary,
    optimality_gap,
    success_rate,
)

from pathfinding.benchmark import summarize, write_csv


def make_record(algo="astar", success=True, cost=10.0, ref=10.0, runtime=1.0, expanded=10):
    return BenchmarkRecord(
        algorithm=algo,
        map_name="m.map",
        scenario_index=0,
        start=(0, 0),
        goal=(1, 1),
        success=success,
        cost=cost,
        reference_cost=ref,
        gap=optimality_gap(cost, ref) if success else float("nan"),
        runtime_ms=runtime,
        expanded=expanded,
        evaluations=0,
        path_len=2,
    )


class TestMetrics(unittest.TestCase):
    def test_gap(self):
        self.assertAlmostEqual(optimality_gap(110.0, 100.0), 0.1)
        self.assertEqual(optimality_gap(100.0, 100.0), 0.0)
        with self.assertRaises(ValueError):
            optimality_gap(1.0, 0.0)

    def test_success_rate(self):
        rows = [make_record(success=True), make_record(success=False)]
        self.assertAlmostEqual(success_rate(rows), 50.0)
        self.assertEqual(success_rate([]), 0.0)

    def test_summary_median_iqr(self):
        s = MetricSummary.from_values("t", [1, 2, 3, 4, 5])
        self.assertEqual(s.n, 5)
        self.assertEqual(s.median, 3.0)
        self.assertAlmostEqual(s.iqr, 2.0)
        self.assertEqual((s.minimum, s.maximum), (1.0, 5.0))

    def test_summary_empty(self):
        s = MetricSummary.from_values("t", [])
        self.assertEqual(s.n, 0)

    def test_benchmark_summarize(self):
        rows = [
            make_record(cost=10.0, ref=10.0, runtime=1.0),
            make_record(cost=11.0, ref=10.0, runtime=3.0),
        ]
        stats = summarize(rows)
        self.assertIn("astar", stats)
        self.assertAlmostEqual(stats["astar"]["median_runtime_ms"], 2.0)

    def test_write_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sub" / "res.csv"
            write_csv([make_record()], out)
            text = out.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("algorithm,map,scenario_index"))
            self.assertEqual(len(text.strip().splitlines()), 2)

    def test_aco_expanded_is_reported_as_not_applicable(self):
        rows = [make_record(algo="aco", expanded=None)]
        stats = summarize(rows)
        self.assertIsNone(stats["aco"]["median_expanded"])

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "aco.csv"
            write_csv(rows, out)
            with out.open(newline="", encoding="utf-8") as fh:
                row = next(csv.DictReader(fh))
            self.assertEqual(row["expanded"], "")


if __name__ == "__main__":
    unittest.main()
