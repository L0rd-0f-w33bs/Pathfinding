"""Unit, property, and MovingAI optimality tests for Jump Point Search (JPS).

Covers Part 4 requirements:
    - strict no-corner-cutting pruning & forced-neighbor rules,
    - iterative cardinal and diagonal jumping + jump cache isolation,
    - optimality equivalence with an independent Dijkstra baseline on random grids,
    - optimality trap counterexample requiring the forced diagonal neighbor,
    - MovingAI benchmark verification (7 maps in default CI; all 70 scenarios
      when ``PATHFINDING_SLOW_TESTS=1``).
"""

from __future__ import annotations

import heapq
import math
import os
import random
import unittest

from tests import DATA_DIR

from pathfinding.algorithms import JPS
from pathfinding.grid import load_movingai_map, parse_movingai_map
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
    """Independent h=0 ground-truth solver under strict no-corner-cutting."""
    if not grid.is_walkable(*start) or not grid.is_walkable(*goal):
        return None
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
        for nx, ny, step in grid.neighbors(*node, allow_corner_cutting=False):
            neighbor = (nx, ny)
            nd = d + step
            if nd + EPS < dist.get(neighbor, INF):
                dist[neighbor] = nd
                heapq.heappush(heap, (nd, neighbor))
    return None


def _assert_valid_jps(case: unittest.TestCase, grid, result, start, goal) -> None:
    case.assertTrue(result.success)
    ok, reason, recomputed = validate_result(
        grid,
        result,
        algorithm="jps",
        start=start,
        goal=goal,
        allow_corner_cutting=False,
    )
    case.assertTrue(ok, reason)
    case.assertAlmostEqual(result.cost, recomputed, places=9)


class TestJPSPruning(unittest.TestCase):
    def test_start_returns_all_legal_neighbors(self):
        grid = grid_from_rows(["...", "...", "..."])
        jps = JPS()
        succ = jps._pruned_successors(grid, (1, 1), 0, 0)
        self.assertEqual(len(succ), 8)

    def test_start_respects_no_corner_cutting(self):
        grid = grid_from_rows([".@.", "...", "..."])
        jps = JPS()
        succ = set(jps._pruned_successors(grid, (1, 1), 0, 0))
        self.assertNotIn((0, 0), succ)
        self.assertNotIn((2, 0), succ)
        self.assertNotIn((1, 0), succ)
        self.assertEqual(len(succ), 5)

    def test_horizontal_forced_neighbors_no_corner_cutting(self):
        # Arriving at (1, 1) moving East (1, 0) from (0, 1).
        # Obstacle at (0, 0) makes (1, 0) forced orthogonal and (2, 0) forced diagonal.
        grid = grid_from_rows([
            "@..",
            "...",
            "...",
        ])
        jps = JPS()
        succ = set(jps._pruned_successors(grid, (1, 1), 1, 0))
        self.assertEqual(succ, {(2, 1), (1, 0), (2, 0)})

    def test_horizontal_forced_diagonal_suppressed_when_forward_blocked(self):
        # Forward (2, 1) is blocked, so diagonal (2, 0) would cut corner and must be omitted.
        grid = grid_from_rows([
            "@..",
            "..@",
            "...",
        ])
        jps = JPS()
        succ = set(jps._pruned_successors(grid, (1, 1), 1, 0))
        self.assertEqual(succ, {(1, 0)})

    def test_vertical_forced_neighbors_no_corner_cutting(self):
        # Arriving at (1, 1) moving South (0, 1) from (1, 0).
        # Obstacle at (2, 0) forces (2, 1) and (2, 2).
        grid = grid_from_rows([
            "..@",
            "...",
            "...",
        ])
        jps = JPS()
        succ = set(jps._pruned_successors(grid, (1, 1), 0, 1))
        self.assertEqual(succ, {(1, 2), (2, 1), (2, 2)})

    def test_diagonal_has_no_forced_neighbors(self):
        # Arriving at (1, 1) moving SE (1, 1) from (0, 0): only natural neighbors.
        grid = grid_from_rows(["...", "...", "..."])
        jps = JPS()
        succ = set(jps._pruned_successors(grid, (1, 1), 1, 1))
        self.assertEqual(succ, {(2, 1), (1, 2), (2, 2)})

    def test_diagonal_prunes_corner_cut_forward(self):
        # Forward orthogonal (2, 1) blocked -> (2, 2) diagonal is illegal.
        grid = grid_from_rows([
            "...",
            "..@",
            "...",
        ])
        jps = JPS()
        succ = set(jps._pruned_successors(grid, (1, 1), 1, 1))
        self.assertEqual(succ, {(1, 2)})


class TestJPSJump(unittest.TestCase):
    def test_jump_straight_to_goal(self):
        grid = grid_from_rows([".....", ".....", "....."])
        jps = JPS()
        self.assertEqual(jps._jump(grid, (0, 1), 1, 0, (4, 1)), (4, 1))

    def test_jump_stops_at_obstacle(self):
        grid = grid_from_rows(["..@..", ".....", "....."])
        jps = JPS()
        self.assertIsNone(jps._jump(grid, (0, 0), 1, 0, (4, 0)))

    def test_jump_stops_at_forced_neighbor(self):
        grid = grid_from_rows([
            ".@...",
            ".....",
            ".....",
        ])
        jps = JPS()
        # Jumping East from (0, 1): at (2, 1), (1, 0) is blocked and (2, 0) is free.
        self.assertEqual(jps._jump(grid, (0, 1), 1, 0, (4, 2)), (2, 1))

    def test_diagonal_jump_stops_on_cardinal_subjump(self):
        grid = grid_from_rows(["....."] * 5)
        jps = JPS()
        # From (0, 0) moving SE toward goal (4, 2): should stop at (2, 2).
        self.assertEqual(jps._jump(grid, (0, 0), 1, 1, (4, 2)), (2, 2))

    def test_diagonal_jump_never_cuts_corner(self):
        grid = grid_from_rows([
            ".@.",
            "...",
            "...",
        ])
        jps = JPS()
        self.assertIsNone(jps._jump(grid, (0, 1), 1, -1, (2, 0)))

    def test_jump_cache_matches_uncached_and_resets_between_goals(self):
        grid = grid_from_rows(["......"] * 6)
        cached = JPS(use_jump_cache=True)
        uncached = JPS(use_jump_cache=False)

        r1_c = cached.solve(grid, (0, 0), (5, 2))
        r1_u = uncached.solve(grid, (0, 0), (5, 2))
        self.assertAlmostEqual(r1_c.cost, r1_u.cost, places=9)

        # Solve with a different goal on the same cached instance: must not reuse stale goal!
        r2_c = cached.solve(grid, (0, 0), (2, 5))
        r2_u = uncached.solve(grid, (0, 0), (2, 5))
        self.assertAlmostEqual(r2_c.cost, r2_u.cost, places=9)
        _assert_valid_jps(self, grid, r2_c, (0, 0), (2, 5))


class TestJPSOptimalityAndBehavior(unittest.TestCase):
    def test_start_equals_goal(self):
        grid = grid_from_rows(["....", "...."])
        res = JPS().solve(grid, (1, 0), (1, 0))
        self.assertTrue(res.success)
        self.assertEqual(res.cost, 0.0)
        self.assertEqual(res.path, [(1, 0)])
        self.assertEqual(res.expanded, 0)

    def test_unreachable_goal_returns_failure(self):
        grid = grid_from_rows([".@.", ".@.", ".@."])
        res = JPS().solve(grid, (0, 1), (2, 1))
        self.assertFalse(res.success)
        self.assertEqual(res.path, [])
        self.assertEqual(res.cost, INF)

    def test_blocked_endpoint_returns_failure(self):
        grid = grid_from_rows(["@..", "...", "..."])
        res = JPS().solve(grid, (0, 0), (2, 2))
        self.assertFalse(res.success)
        self.assertIn("obstacle", res.extra.get("error", ""))

    def test_corner_cutting_forbidden(self):
        grid = grid_from_rows(["...", "..@", "..."])
        res = JPS().solve(grid, (1, 1), (2, 2))
        self.assertTrue(res.success)
        self.assertAlmostEqual(res.cost, 2.0, places=9)
        _assert_valid_jps(self, grid, res, (1, 1), (2, 2))

    def test_forced_diagonal_needed_for_optimality(self):
        # Start (0, 1) -> Goal (2, 0), obstacle at (1, 0): wait, (0,0) blocked:
        # @..
        # ...
        # From (0, 1) moving East to (1, 1), (0, 0) is blocked so (2, 0) is forced diagonal!
        grid = grid_from_rows([
            "@..",
            "...",
            "...",
        ])
        res = JPS().solve(grid, (0, 1), (2, 0))
        _assert_valid_jps(self, grid, res, (0, 1), (2, 0))
        self.assertAlmostEqual(res.cost, 1.0 + math.sqrt(2.0), places=9)

    def test_matches_dijkstra_on_random_grids(self):
        rng = random.Random(202604)
        jps = JPS()
        jps_cached = JPS(use_jump_cache=True)
        for i in range(40):
            n = rng.randint(8, 24)
            density = rng.choice([0.15, 0.25, 0.35])
            grid = random_grid(rng, n, density=density)
            start, goal = (0, 0), (n - 1, n - 1)
            ref = dijkstra(grid, start, goal)
            with self.subTest(case=i, n=n, density=density):
                res = jps.solve(grid, start, goal)
                res_c = jps_cached.solve(grid, start, goal)
                if ref is None:
                    self.assertFalse(res.success)
                    self.assertFalse(res_c.success)
                else:
                    _assert_valid_jps(self, grid, res, start, goal)
                    _assert_valid_jps(self, grid, res_c, start, goal)
                    self.assertAlmostEqual(res.cost, ref, places=9)
                    self.assertAlmostEqual(res_c.cost, ref, places=9)

    def test_tie_break_none_and_invalid_args(self):
        grid = grid_from_rows([".....", "..@@.", ".@...", "...@.", "....."])
        r_h = JPS(tie_break="h").solve(grid, (0, 0), (4, 4))
        r_none = JPS(tie_break="none").solve(grid, (0, 0), (4, 4))
        _assert_valid_jps(self, grid, r_h, (0, 0), (4, 4))
        _assert_valid_jps(self, grid, r_none, (0, 0), (4, 4))
        self.assertAlmostEqual(r_h.cost, r_none.cost, places=9)

        with self.assertRaises(ValueError):
            JPS(heuristic="bad")
        with self.assertRaises(ValueError):
            JPS(tie_break="bad")


class TestJPSMovingAI(unittest.TestCase):
    def _check_scenarios(self, per_file: int | None) -> int:
        cache = {}
        checked = 0
        jps = JPS()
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
                    res = jps.solve(grid, sc.start, sc.goal)
                    _assert_valid_jps(self, grid, res, sc.start, sc.goal)
                    self.assertAlmostEqual(
                        res.cost, sc.optimal_distance, delta=1e-5
                    )
                    checked += 1
        return checked

    def test_one_scenario_per_map(self):
        self.assertEqual(self._check_scenarios(per_file=1), 7)

    @unittest.skipUnless(
        os.environ.get("PATHFINDING_SLOW_TESTS"),
        "set PATHFINDING_SLOW_TESTS=1 to check all 70 MovingAI scenarios",
    )
    def test_all_70_scenarios_match_optimal_distance(self):
        self.assertEqual(self._check_scenarios(per_file=None), 70)


if __name__ == "__main__":
    unittest.main()
