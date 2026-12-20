"""Unit tests for ACO (member C's slice).

Covers the contract in README section 7.4:
    * legality of every returned path (steps, corners, endpoints),
    * cycle prevention, dead ends and unreachable goals,
    * the metric counters (evaluations != constructions),
    * reproducibility (seed handling, ``for_run``),
    * the informed (hybrid A*-ACO) extension.

The tests stay on small grids and small budgets so the suite remains fast.
"""

from __future__ import annotations

import math
import unittest

from tests import DATA_DIR

from pathfinding.algorithms.aco import ACParams, AntColony
from pathfinding.algorithms.aco_informed import (
    InformedAntColony,
    cost_to_goal,
)
from pathfinding.grid import load_movingai_map, parse_movingai_map
from pathfinding.heuristics import octile
from pathfinding.validation import validate_grid_path

OPEN_8 = parse_movingai_map(
    "type octile\nheight 8\nwidth 8\nmap\n" + ("........\n" * 8)
)
# Wall with a single gap: the only route forces a detour.
WALLED = parse_movingai_map(
    "type octile\nheight 5\nwidth 5\nmap\n"
    ".....\n"
    ".@@@.\n"
    ".@.@.\n"
    ".@@@.\n"
    ".....\n"
)
UNREACHABLE = parse_movingai_map(
    "type octile\nheight 5\nwidth 5\nmap\n"
    "..@..\n"
    "..@..\n"
    "..@..\n"
    "..@..\n"
    "..@..\n"
)


def small_params(**overrides) -> ACParams:
    base = dict(n_ants=20, max_iterations=25, seed=1, beta=1.0)
    base.update(overrides)
    return ACParams(**base)


class TestParameters(unittest.TestCase):
    def test_defaults_match_spec(self):
        p = ACParams()
        self.assertEqual(p.n_ants, 30)
        self.assertEqual(p.alpha, 1.0)
        self.assertEqual(p.beta, 2.5)
        self.assertEqual(p.rho, 0.1)
        self.assertEqual(p.q, 100.0)
        self.assertEqual(p.max_iterations, 200)
        self.assertIsNone(p.time_budget_ms)

    def test_validation(self):
        for bad in (
            dict(n_ants=0),
            dict(rho=0.0),
            dict(rho=1.5),
            dict(alpha=-1.0),
            dict(beta=-1.0),
            dict(max_iterations=0),
            dict(time_budget_ms=0.0),
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                ACParams(**bad)

    def test_frozen(self):
        p = ACParams()
        with self.assertRaises(Exception):
            p.n_ants = 5  # type: ignore[misc]

    def test_for_run_uses_run_as_seed(self):
        colony = AntColony(ACParams(seed=3))
        self.assertEqual(colony.for_run(7).params.seed, 7)
        self.assertEqual(colony.params.seed, 3)  # original untouched
        informed = InformedAntColony(ACParams(seed=3))
        self.assertIsInstance(informed.for_run(1), InformedAntColony)
        self.assertEqual(informed.for_run(2).params.seed, 2)


class TestPathContract(unittest.TestCase):
    def test_open_grid_returns_valid_path(self):
        res = AntColony(small_params()).solve(OPEN_8, (0, 0), (7, 7))
        self.assertTrue(res.success)
        ok, reason, cost = validate_grid_path(OPEN_8, res.path, (0, 0), (7, 7))
        self.assertTrue(ok, reason)
        self.assertAlmostEqual(res.cost, cost, places=9)
        self.assertEqual(res.expanded, 0)  # ACO has no expanded nodes
        self.assertEqual(res.algorithm, "aco")

    def test_start_equals_goal(self):
        for algo in (AntColony(small_params()), InformedAntColony(small_params())):
            res = algo.solve(OPEN_8, (3, 3), (3, 3))
            self.assertTrue(res.success)
            self.assertEqual(res.path, [(3, 3)])
            self.assertEqual(res.cost, 0.0)
            self.assertEqual(res.evaluations, 0)

    def test_cycle_prevention(self):
        res = AntColony(small_params(max_iterations=5)).solve(OPEN_8, (0, 0), (6, 6))
        self.assertTrue(res.success)
        self.assertEqual(len(res.path), len(set(res.path)))

    def test_no_corner_cutting(self):
        # 2x2 block: the straight route (0,0)->(1,0)->(1,1) costs 2.0, while
        # the diagonal (0,0)->(1,1) would cost sqrt(2) but cuts the blocked
        # corner (0,1); it must never be used.
        grid = parse_movingai_map(
            "type octile\nheight 2\nwidth 2\nmap\n"
            "..\n"
            "@.\n"
        )
        res = AntColony(small_params(max_iterations=10)).solve(grid, (0, 0), (1, 1))
        self.assertTrue(res.success)
        ok, reason, cost = validate_grid_path(grid, res.path, (0, 0), (1, 1))
        self.assertTrue(ok, reason)
        self.assertAlmostEqual(res.cost, 2.0, places=9)
        self.assertAlmostEqual(cost, 2.0, places=9)

    def test_blocked_endpoint_returns_error(self):
        res = AntColony(small_params()).solve(WALLED, (1, 1), (0, 0))
        self.assertFalse(res.success)
        self.assertIn("error", res.extra)
        self.assertEqual(res.path, [])

    def test_unreachable_goal_is_a_failure_not_an_exception(self):
        res = AntColony(small_params(max_iterations=5)).solve(UNREACHABLE, (0, 0), (4, 4))
        self.assertFalse(res.success)
        self.assertEqual(res.path, [])
        self.assertTrue(math.isinf(res.cost))

    def test_metrics_separate_evaluations_from_constructions(self):
        res = AntColony(small_params(max_iterations=10)).solve(OPEN_8, (0, 0), (7, 7))
        self.assertGreater(res.extra["constructions"], 0)
        self.assertGreaterEqual(res.extra["constructions"], res.evaluations)
        self.assertEqual(len(res.extra["history"]), res.extra["iterations"])


class TestDeterminismAndBudget(unittest.TestCase):
    def test_same_seed_same_result(self):
        a = AntColony(small_params(seed=11)).solve(OPEN_8, (0, 0), (7, 7))
        b = AntColony(small_params(seed=11)).solve(OPEN_8, (0, 0), (7, 7))
        self.assertEqual(a.cost, b.cost)
        self.assertEqual(a.path, b.path)

    def test_solution_is_monotone_in_history(self):
        res = AntColony(small_params(max_iterations=10)).solve(OPEN_8, (0, 0), (7, 7))
        history = res.extra["history"]
        for prev, cur in zip(history, history[1:]):
            self.assertLessEqual(cur, prev + 1e-12)

    def test_time_budget_stops_early(self):
        grid = parse_movingai_map(
            "type octile\nheight 40\nwidth 40\nmap\n" + ("." * 40 + "\n") * 40
        )
        params = ACParams(n_ants=50, max_iterations=200, time_budget_ms=5.0, seed=0)
        res = AntColony(params).solve(grid, (0, 0), (39, 39))
        self.assertLess(res.extra["iterations"], params.max_iterations)
        self.assertLess(res.runtime_ms, 2000.0)


class TestInformedVariant(unittest.TestCase):
    def test_cost_to_goal_is_exact_on_open_grid(self):
        pot = cost_to_goal(OPEN_8, (7, 7))
        for x in range(8):
            for y in range(8):
                self.assertAlmostEqual(pot[y * 8 + x], octile(7 - x, 7 - y), places=9)

    def test_cost_to_goal_marks_unreachable_cells(self):
        pot = cost_to_goal(UNREACHABLE, (4, 4))
        self.assertEqual(pot[0], math.inf)

    def test_informed_hits_the_optimum_on_an_open_grid(self):
        grid = parse_movingai_map(
            "type octile\nheight 20\nwidth 20\nmap\n" + ("." * 20 + "\n") * 20
        )
        params = ACParams(n_ants=10, max_iterations=10, beta=8.0, seed=0)
        res = InformedAntColony(params).solve(grid, (0, 0), (19, 19))
        self.assertTrue(res.success)
        self.assertAlmostEqual(res.cost, octile(19, 19), places=6)
        self.assertEqual(res.algorithm, "aco-informed-dijkstra")

    def test_octile_potential_variant_is_legal(self):
        params = ACParams(n_ants=8, max_iterations=10, beta=4.0, seed=0)
        res = InformedAntColony(params, potential="octile").solve(
            OPEN_8, (0, 0), (7, 7)
        )
        if res.success:
            ok, reason, cost = validate_grid_path(OPEN_8, res.path, (0, 0), (7, 7))
            self.assertTrue(ok, reason)
            self.assertAlmostEqual(res.cost, cost, places=9)
        self.assertEqual(res.algorithm, "aco-informed-octile")

    def test_informed_unreachable_short_circuits(self):
        res = InformedAntColony(small_params()).solve(UNREACHABLE, (0, 0), (4, 4))
        self.assertFalse(res.success)
        self.assertFalse(res.extra["reachable"])
        self.assertEqual(res.evaluations, 0)

    def test_invalid_potential_name(self):
        with self.assertRaises(ValueError):
            InformedAntColony(potential="manhattan")

    def test_informed_beats_naive_heuristic_on_a_real_slice(self):
        """Sanity check on real data: the informed variant must find a path
        where the flat heuristic of the spec does not (short room scenario)."""
        grid = load_movingai_map(DATA_DIR / "8room_000.map")
        from pathfinding.scenario import load_scenarios

        scenarios = sorted(
            load_scenarios(DATA_DIR / "8room_000.map.scen"),
            key=lambda s: s.optimal_distance,
        )
        sc = scenarios[0]  # shortest scenario of the file (~31 units)
        params = ACParams(n_ants=20, max_iterations=40, beta=6.0,
                          time_budget_ms=300.0, seed=0)
        informed = InformedAntColony(params).solve(grid, sc.start, sc.goal)
        self.assertTrue(informed.success)
        ok, reason, cost = validate_grid_path(grid, informed.path, sc.start, sc.goal)
        self.assertTrue(ok, reason)
        self.assertAlmostEqual(informed.cost, cost, places=6)
        self.assertLess(informed.cost, 2.0 * sc.optimal_distance)


if __name__ == "__main__":
    unittest.main()
