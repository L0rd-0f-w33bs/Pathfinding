"""Property checks for A* and the octile heuristic.

These tests support the A* analysis deliverables:

    - admissibility/consistency empirical checks;
    - Manhattan inadmissible counterexample;
    - A* cost equals an independent Dijkstra baseline;
    - path/cost validation through the shared validator;
    - one MovingAI scenario per map in CI, all 70 scenarios opt-in.
"""

from __future__ import annotations

import heapq
import math
import os
import random
import unittest

from tests import DATA_DIR

from pathfinding.algorithms import AStar
from pathfinding.grid import load_movingai_map, parse_movingai_map
from pathfinding.heuristics import euclidean, manhattan, octile
from pathfinding.scenario import load_scenarios
from pathfinding.validation import validate_result

EPS = 1e-9
INF = float("inf")


def grid_from_rows(rows: list[str]):
    height = len(rows)
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("rows must have equal length")
    text = (
        f"type octile\nheight {height}\nwidth {width}\nmap\n"
        + "\n".join(rows)
        + "\n"
    )
    return parse_movingai_map(text)


def random_grid(rng: random.Random, n: int, density: float = 0.25):
    rows = [
        "".join("@" if rng.random() < density else "." for _ in range(n))
        for _ in range(n)
    ]
    rows[0] = "." + rows[0][1:]
    rows[-1] = rows[-1][:-1] + "."
    return grid_from_rows(rows)


def dijkstra(grid, start, goal) -> float | None:
    """Independent h=0 baseline used as ground truth."""
    if start == goal:
        return 0.0
    dist = {start: 0.0}
    closed = set()
    heap = [(0.0, start)]
    while heap:
        d, node = heapq.heappop(heap)
        if node in closed:
            continue
        if d > dist.get(node, INF) + EPS:
            continue
        closed.add(node)
        if node == goal:
            return d
        for nx, ny, step in grid.neighbors(*node):
            neighbor = (nx, ny)
            nd = d + step
            if nd + EPS < dist.get(neighbor, INF):
                dist[neighbor] = nd
                heapq.heappush(heap, (nd, neighbor))
    return None


def _assert_valid_result(case, grid, result, start, goal, **kwargs):
    case.assertTrue(result.success)
    ok, reason, recomputed = validate_result(
        grid,
        result,
        algorithm="astar",
        start=start,
        goal=goal,
        **kwargs,
    )
    case.assertTrue(ok, reason)
    case.assertAlmostEqual(result.cost, recomputed, places=9)


class TestHeuristicProperties(unittest.TestCase):
    def test_octile_and_euclidean_are_consistent(self):
        rng = random.Random(11)
        for name, fn in (("octile", octile), ("euclidean", euclidean)):
            for _ in range(30):
                n = rng.randint(6, 16)
                grid = random_grid(rng, n, density=0.2)
                gx = gy = n - 1
                for y in range(n):
                    for x in range(n):
                        if not grid.is_walkable(x, y):
                            continue
                        hu = fn(x - gx, y - gy)
                        for nx, ny, step in grid.neighbors(x, y):
                            hv = fn(nx - gx, ny - gy)
                            self.assertLessEqual(
                                hu,
                                step + hv + 1e-9,
                                f"{name} inconsistent at {(x, y)} -> {(nx, ny)}",
                            )

    def test_manhattan_is_inadmissible_counterexample(self):
        rows = [".....", "..@@.", ".@...", "...@.", "....."]
        grid = grid_from_rows(rows)
        start, goal = (0, 0), (4, 4)

        optimal = dijkstra(grid, start, goal)
        self.assertIsNotNone(optimal)
        self.assertAlmostEqual(optimal, 6.0 + math.sqrt(2.0), places=9)
        self.assertAlmostEqual(manhattan(4, 4), 8.0)
        self.assertGreater(manhattan(4, 4), optimal)

        octile_result = AStar().solve(grid, start, goal)
        self.assertTrue(octile_result.success)
        self.assertAlmostEqual(octile_result.cost, optimal, places=9)

        manhattan_result = AStar(heuristic="manhattan").solve(grid, start, goal)
        self.assertTrue(manhattan_result.success)
        self.assertGreater(manhattan_result.cost, optimal + 1e-9)


class TestAStarOptimality(unittest.TestCase):
    def test_matches_dijkstra_on_random_maps(self):
        rng = random.Random(2026)
        for i in range(30):
            n = rng.randint(8, 20)
            grid = random_grid(rng, n, density=0.25)
            start, goal = (0, 0), (n - 1, n - 1)
            reference = dijkstra(grid, start, goal)
            with self.subTest(case=i):
                result = AStar().solve(grid, start, goal)
                if reference is None:
                    self.assertFalse(result.success)
                else:
                    _assert_valid_result(self, grid, result, start, goal)
                    self.assertAlmostEqual(result.cost, reference, places=9)

    def test_tie_break_none_is_still_optimal(self):
        grid = grid_from_rows([".....", "..@@.", ".@...", "...@.", "....."])
        start, goal = (0, 0), (4, 4)
        default = AStar().solve(grid, start, goal)
        no_tie = AStar(tie_break="none").solve(grid, start, goal)
        self.assertTrue(no_tie.success)
        self.assertAlmostEqual(default.cost, no_tie.cost, places=9)


class TestAStarBehaviour(unittest.TestCase):
    def test_start_equals_goal(self):
        grid = grid_from_rows(["....", "...."])
        result = AStar().solve(grid, (1, 0), (1, 0))
        self.assertTrue(result.success)
        self.assertEqual(result.cost, 0.0)
        self.assertEqual(result.path, [(1, 0)])
        self.assertEqual(result.expanded, 0)

    def test_blocked_map_returns_failure_without_exception(self):
        grid = grid_from_rows([".@."])
        result = AStar().solve(grid, (0, 0), (2, 0))
        self.assertFalse(result.success)
        self.assertEqual(result.path, [])
        self.assertEqual(result.cost, INF)

    def test_blocked_endpoint_returns_failure(self):
        grid = grid_from_rows(["@..", "...", "..."])
        result = AStar().solve(grid, (0, 0), (2, 0))
        self.assertFalse(result.success)
        self.assertIn("obstacle", result.extra.get("error", ""))

    def test_corner_cutting_is_disabled_by_default(self):
        grid = grid_from_rows(["...", "..@", "..."])
        start, goal = (1, 1), (2, 2)

        strict = AStar().solve(grid, start, goal)
        self.assertTrue(strict.success)
        self.assertAlmostEqual(strict.cost, 2.0, places=9)
        _assert_valid_result(self, grid, strict, start, goal)

        cutting = AStar(allow_corner_cutting=True).solve(grid, start, goal)
        self.assertTrue(cutting.success)
        self.assertAlmostEqual(cutting.cost, math.sqrt(2.0), places=9)
        _assert_valid_result(
            self,
            grid,
            cutting,
            start,
            goal,
            allow_corner_cutting=True,
        )

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            AStar(heuristic="does-not-exist")
        with self.assertRaises(ValueError):
            AStar(tie_break="bad")

    def test_metrics_are_populated(self):
        grid = grid_from_rows(["....", "....", "...."])
        result = AStar().solve(grid, (0, 0), (3, 2))
        self.assertTrue(result.success)
        self.assertGreaterEqual(result.expanded, 0)
        self.assertGreater(result.generated, 0)
        self.assertGreater(result.extra.get("max_open", 0), 0)


class TestMovingAIOptimum(unittest.TestCase):
    def _check_scenarios(self, per_file: int | None) -> int:
        cache = {}
        checked = 0
        for scen_path in sorted(DATA_DIR.glob("*.scen")):
            scenarios = load_scenarios(scen_path)
            if per_file is not None:
                scenarios = scenarios[:per_file]
            for sc in scenarios:
                grid = cache.get(sc.map_name)
                if grid is None:
                    grid = load_movingai_map(DATA_DIR / sc.map_name)
                    cache[sc.map_name] = grid
                with self.subTest(map=sc.map_name, index=sc.index):
                    result = AStar().solve(grid, sc.start, sc.goal)
                    self.assertTrue(result.success)
                    self.assertAlmostEqual(
                        result.cost, sc.optimal_distance, delta=1e-5
                    )
                    _assert_valid_result(self, grid, result, sc.start, sc.goal)
                    checked += 1
        return checked

    def test_one_scenario_per_map(self):
        self.assertEqual(self._check_scenarios(per_file=1), 7)

    @unittest.skipUnless(
        os.environ.get("PATHFINDING_SLOW_TESTS"),
        "set PATHFINDING_SLOW_TESTS=1 to check all 70 scenarios",
    )
    def test_all_70_scenarios_match_optimal_distance(self):
        self.assertEqual(self._check_scenarios(per_file=None), 70)


if __name__ == "__main__":
    unittest.main()
