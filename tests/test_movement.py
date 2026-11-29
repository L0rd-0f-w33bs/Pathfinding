from __future__ import annotations

import math
import unittest

from pathfinding.heuristics import euclidean, get_heuristic, manhattan, octile
from pathfinding.movement import move_cost

SQRT2 = math.sqrt(2)


class TestMovement(unittest.TestCase):
    def test_orthogonal(self):
        self.assertEqual(move_cost(1, 0), 1.0)
        self.assertEqual(move_cost(0, -1), 1.0)

    def test_diagonal(self):
        for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            self.assertAlmostEqual(move_cost(dx, dy), SQRT2)

    def test_identity(self):
        self.assertEqual(move_cost(0, 0), 0.0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            move_cost(2, 0)


class TestHeuristics(unittest.TestCase):
    def test_octile_zero(self):
        self.assertEqual(octile(0, 0), 0.0)

    def test_octile_values(self):
        self.assertAlmostEqual(octile(3, 4), 4 + 3 * (SQRT2 - 1))
        self.assertAlmostEqual(octile(5, 0), 5.0)
        self.assertAlmostEqual(octile(-3, 4), 4 + 3 * (SQRT2 - 1))

    def test_euclidean(self):
        self.assertAlmostEqual(euclidean(3, 4), 5.0)

    def test_manhattan(self):
        self.assertEqual(manhattan(3, -4), 7)

    def test_octile_not_greater_than_euclidean_multiple(self):
        # On an 8-connected grid: euclid <= octile <= sqrt(2) * euclid.
        for dx, dy in ((3, 4), (10, 1), (0, 7)):
            self.assertGreaterEqual(octile(dx, dy), euclidean(dx, dy))
            self.assertLessEqual(octile(dx, dy), SQRT2 * euclidean(dx, dy))

    def test_get_heuristic(self):
        self.assertIs(get_heuristic("octile"), octile)
        with self.assertRaises(ValueError):
            get_heuristic("chebyshev")


if __name__ == "__main__":
    unittest.main()
