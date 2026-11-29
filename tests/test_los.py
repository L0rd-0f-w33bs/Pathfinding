"""LOS tests.

Behaviour tests are skipped while the project is a skeleton. When
``supercover_cells`` / ``has_line_of_sight`` are implemented, remove the
``@unittest.skip`` decorators.
"""

from __future__ import annotations

import unittest

from tests import DATA_DIR

from pathfinding.grid import load_movingai_map, parse_movingai_map
from pathfinding.los import has_line_of_sight, make_los_checker, supercover_cells

CORE_STATUS = "core not implemented yet"


class TestLOSInterface(unittest.TestCase):
    def test_factory(self):
        self.assertIs(make_los_checker("supercover"), has_line_of_sight)
        with self.assertRaises(ValueError):
            make_los_checker("does-not-exist")

    def test_not_implemented_yet(self):
        self.assertRaises(NotImplementedError, supercover_cells, (0, 0), (1, 1))


@unittest.skip(CORE_STATUS)
class TestSupercover(unittest.TestCase):
    def test_same_point(self):
        self.assertEqual(supercover_cells((2, 3), (2, 3)), [(2, 3)])

    def test_horizontal(self):
        self.assertEqual(
            supercover_cells((0, 0), (3, 0)), [(0, 0), (1, 0), (2, 0), (3, 0)]
        )

    def test_diagonal_unit(self):
        self.assertEqual(supercover_cells((0, 0), (1, 1)), [(0, 0), (1, 1)])

    def test_diagonal_long(self):
        cells = supercover_cells((0, 0), (3, 3))
        self.assertEqual(cells[0], (0, 0))
        self.assertEqual(cells[-1], (3, 3))
        self.assertTrue(all(x == y for x, y in cells))


@unittest.skip(CORE_STATUS)
class TestLineOfSight(unittest.TestCase):
    def test_open_line(self):
        g = parse_movingai_map("type octile\nheight 1\nwidth 4\nmap\n....\n")
        self.assertTrue(has_line_of_sight(g, (0, 0), (3, 0)))

    def test_blocked_by_obstacle(self):
        g = parse_movingai_map("type octile\nheight 1\nwidth 4\nmap\n..@.\n")
        self.assertFalse(has_line_of_sight(g, (0, 0), (3, 0)))

    def test_unit_diagonal_with_free_corner(self):
        # All four cells at the junction are free -> LOS must be valid. If not,
        # every diagonal step is rejected and Theta* degrades to 4-connected.
        g = parse_movingai_map("type octile\nheight 2\nwidth 2\nmap\n..\n..\n")
        self.assertTrue(has_line_of_sight(g, (0, 0), (1, 1)))

    def test_touching_obstacle_corner_is_invalid(self):
        g = parse_movingai_map("type octile\nheight 2\nwidth 2\nmap\n.@\n..\n")
        self.assertFalse(has_line_of_sight(g, (1, 0), (0, 1)))

    def test_real_map(self):
        g = load_movingai_map(DATA_DIR / "8room_000.map")
        self.assertTrue(has_line_of_sight(g, (0, 0), (0, 0)))


if __name__ == "__main__":
    unittest.main()
