from __future__ import annotations

import math
import unittest

from pathfinding.algorithms.base import SearchResult
from pathfinding.grid import parse_movingai_map
from pathfinding.validation import (
    validate_any_angle_path,
    validate_grid_path,
    validate_result,
)

OPEN3 = parse_movingai_map("type octile\nheight 3\nwidth 3\nmap\n...\n...\n...\n")
BLOCKED_CORNER = parse_movingai_map("type octile\nheight 2\nwidth 2\nmap\n.@\n..\n")
BLOCKED_LOS = parse_movingai_map("type octile\nheight 3\nwidth 3\nmap\n.@.\n...\n...\n")


class TestGridPath(unittest.TestCase):
    def test_valid_path(self):
        ok, reason, cost = validate_grid_path(OPEN3, [(0, 0), (1, 0), (1, 1)], (0, 0), (1, 1))
        self.assertTrue(ok, reason)
        self.assertAlmostEqual(cost, 2.0)

    def test_valid_diagonal(self):
        ok, _, cost = validate_grid_path(OPEN3, [(0, 0), (1, 1)], (0, 0), (1, 1))
        self.assertTrue(ok)
        self.assertAlmostEqual(cost, math.sqrt(2))

    def test_corner_cutting_is_invalid(self):
        ok, reason, _ = validate_grid_path(BLOCKED_CORNER, [(0, 0), (1, 1)], (0, 0), (1, 1))
        self.assertFalse(ok)
        self.assertIn("corner", reason)

    def test_bad_endpoints(self):
        ok, reason, _ = validate_grid_path(OPEN3, [(1, 0), (1, 1)], (0, 0), (1, 1))
        self.assertFalse(ok)
        self.assertIn("endpoints", reason)

    def test_non_unit_step(self):
        ok, reason, _ = validate_grid_path(OPEN3, [(0, 0), (2, 0)], (0, 0), (2, 0))
        self.assertFalse(ok)
        self.assertIn("non-unit", reason)


class TestAnyAnglePath(unittest.TestCase):
    def test_valid_any_angle(self):
        ok, reason, cost = validate_any_angle_path(OPEN3, [(0, 0), (2, 2)], (0, 0), (2, 2))
        self.assertTrue(ok, reason)
        self.assertAlmostEqual(cost, 2 * math.sqrt(2))

    def test_los_blocked(self):
        ok, reason, _ = validate_any_angle_path(BLOCKED_LOS, [(0, 0), (2, 2)], (0, 0), (2, 2))
        self.assertFalse(ok)
        self.assertIn("line of sight", reason)


class TestValidateResult(unittest.TestCase):
    def test_cost_mismatch(self):
        res = SearchResult(algorithm="astar", success=True, path=[(0, 0), (1, 0)], cost=99.0)
        ok, reason, _ = validate_result(OPEN3, res, algorithm="astar", start=(0, 0), goal=(1, 0))
        self.assertFalse(ok)
        self.assertIn("cost", reason)

    def test_failure_is_valid(self):
        res = SearchResult(algorithm="astar", success=False)
        ok, _, _ = validate_result(OPEN3, res, algorithm="astar", start=(0, 0), goal=(2, 2))
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
