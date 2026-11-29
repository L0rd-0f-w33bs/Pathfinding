from __future__ import annotations

import unittest

from tests import DATA_DIR

from pathfinding.grid import Grid, load_movingai_map, parse_movingai_map

SAMPLE = """type octile
height 3
width 4
map
.@..
....
..@.
"""


class TestParse(unittest.TestCase):
    def test_parse_basic(self):
        g = parse_movingai_map(SAMPLE, name="sample")
        self.assertEqual((g.width, g.height), (4, 3))
        self.assertEqual(g.cells[0], ".@..")
        self.assertEqual(g.name, "sample")

    def test_walkable(self):
        g = parse_movingai_map(SAMPLE)
        self.assertTrue(g.is_walkable(0, 0))
        self.assertFalse(g.is_walkable(1, 0))
        self.assertFalse(g.is_walkable(-1, 0))
        self.assertFalse(g.is_walkable(4, 0))
        self.assertFalse(g.is_walkable(2, 2))

    def test_tree_is_blocked(self):
        g = parse_movingai_map(
            "type octile\nheight 1\nwidth 3\nmap\n.TG\n"
        )
        self.assertTrue(g.is_walkable(0, 0))
        self.assertFalse(g.is_walkable(1, 0))
        self.assertTrue(g.is_walkable(2, 0))

    def test_row_length_mismatch(self):
        bad = "type octile\nheight 2\nwidth 3\nmap\n...\n....\n"
        with self.assertRaises(ValueError):
            parse_movingai_map(bad)

    def test_declared_height_mismatch(self):
        bad = "type octile\nheight 3\nwidth 3\nmap\n...\n...\n"
        with self.assertRaises(ValueError):
            parse_movingai_map(bad)

    def test_bad_header(self):
        with self.assertRaises(ValueError):
            parse_movingai_map("height 3\nwidth 4\nmap\n")

    def test_neighbors_no_corner_cutting(self):
        g = parse_movingai_map(SAMPLE)
        got = {(x, y) for x, y, _ in g.neighbors(0, 1)}
        # (1,0) is blocked; (1,2) is free and both orthogonal cells are free.
        self.assertEqual(got, {(0, 0), (1, 1), (0, 2), (1, 2)})

    def test_corner_cutting_toggle(self):
        g = parse_movingai_map("type octile\nheight 3\nwidth 3\nmap\n...\n..@\n...\n")
        without = {(x, y) for x, y, _ in g.neighbors(1, 1)}
        with_cc = {(x, y) for x, y, _ in g.neighbors(1, 1, allow_corner_cutting=True)}
        self.assertNotIn((2, 2), without)  # (2,1) is an obstacle -> cutting banned
        self.assertIn((2, 2), with_cc)

    def test_real_map(self):
        g = load_movingai_map(DATA_DIR / "8room_000.map")
        self.assertEqual((g.width, g.height), (512, 512))
        self.assertEqual(g.name, "8room_000.map")
        self.assertEqual(sum(row.count("@") for row in g.cells), 54913)
        self.assertEqual(sum(row.count("T") for row in g.cells), 589)


class TestGridValidation(unittest.TestCase):
    def test_dimensions(self):
        with self.assertRaises(ValueError):
            Grid(width=0, height=1, cells=("",))

    def test_cell_count(self):
        with self.assertRaises(ValueError):
            Grid(width=1, height=2, cells=(".",))


if __name__ == "__main__":
    unittest.main()
