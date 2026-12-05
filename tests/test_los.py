"""LOS tests.

The supercover tests pin the definition used by ``has_line_of_sight``:
a segment includes every cell it passes through *or touches*, so an exact
corner crossing adds the two side cells as well as the diagonal one.
"""

from __future__ import annotations

import unittest

from tests import DATA_DIR

from pathfinding.grid import load_movingai_map, parse_movingai_map
from pathfinding.los import (
    _bresenham_los,
    has_line_of_sight,
    make_los_checker,
    supercover_cells,
)


class TestLOSInterface(unittest.TestCase):
    def test_factory(self):
        self.assertIs(make_los_checker("supercover"), has_line_of_sight)
        with self.assertRaises(ValueError):
            make_los_checker("does-not-exist")


class TestSupercover(unittest.TestCase):
    def test_same_point(self):
        self.assertEqual(supercover_cells((2, 3), (2, 3)), [(2, 3)])

    def test_horizontal(self):
        self.assertEqual(
            supercover_cells((0, 0), (3, 0)), [(0, 0), (1, 0), (2, 0), (3, 0)]
        )

    def test_vertical(self):
        self.assertEqual(
            supercover_cells((1, 0), (1, 2)), [(1, 0), (1, 1), (1, 2)]
        )

    def test_diagonal_unit_touches_four_cells(self):
        # The segment goes exactly through the corner shared by four cells,
        # so it touches all four.
        cells = supercover_cells((0, 0), (1, 1))
        self.assertCountEqual(cells, [(0, 0), (1, 0), (0, 1), (1, 1)])

    def test_diagonal_long(self):
        cells = supercover_cells((0, 0), (3, 3))
        self.assertEqual(cells[0], (0, 0))
        self.assertEqual(cells[-1], (3, 3))
        self.assertIn((1, 0), cells)
        self.assertIn((0, 1), cells)
        for x, y in cells:
            self.assertLessEqual(abs(x - y), 1)


class TestLineOfSight(unittest.TestCase):
    def test_open_line(self):
        g = parse_movingai_map("type octile\nheight 1\nwidth 4\nmap\n....\n")
        self.assertTrue(has_line_of_sight(g, (0, 0), (3, 0)))

    def test_blocked_by_obstacle(self):
        g = parse_movingai_map("type octile\nheight 1\nwidth 4\nmap\n..@.\n")
        self.assertFalse(has_line_of_sight(g, (0, 0), (3, 0)))

    def test_blocked_endpoint(self):
        g = parse_movingai_map("type octile\nheight 2\nwidth 2\nmap\n.@\n..\n")
        self.assertFalse(has_line_of_sight(g, (1, 0), (0, 1)))

    def test_unit_diagonal_with_free_corner(self):
        # All four cells at the junction are free -> LOS must be valid. If not,
        # every diagonal step is rejected and Theta* degrades to 4-connected.
        g = parse_movingai_map("type octile\nheight 2\nwidth 2\nmap\n..\n..\n")
        self.assertTrue(has_line_of_sight(g, (0, 0), (1, 1)))

    def test_diagonal_with_blocked_orthogonal_cell(self):
        g = parse_movingai_map("type octile\nheight 2\nwidth 2\nmap\n.@\n..\n")
        self.assertFalse(has_line_of_sight(g, (0, 0), (1, 1)))

    def test_touching_obstacle_corner_is_invalid(self):
        # The line (0,0) -> (2,2) only touches the obstacles (1,0) and (0,1)
        # at a corner; that is still not a legal shortcut.
        g = parse_movingai_map(
            "type octile\nheight 3\nwidth 3\nmap\n.@.\n@..\n...\n"
        )
        self.assertFalse(has_line_of_sight(g, (0, 0), (2, 2)))

    def test_bresenham_allows_corner_squeeze(self):
        # Ablation variant: it only visits the cells whose centre is on the
        # line, so it misses the two obstacles touched at the corner.
        g = parse_movingai_map(
            "type octile\nheight 3\nwidth 3\nmap\n.@.\n@..\n...\n"
        )
        self.assertTrue(_bresenham_los(g, (0, 0), (2, 2)))

    def test_real_map(self):
        g = load_movingai_map(DATA_DIR / "8room_000.map")
        self.assertTrue(has_line_of_sight(g, (1, 0), (1, 0)))


if __name__ == "__main__":
    unittest.main()
