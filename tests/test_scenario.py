from __future__ import annotations

import unittest

from tests import DATA_DIR

from pathfinding.grid import load_movingai_map
from pathfinding.scenario import group_by_map, load_scenarios, parse_scenarios

SAMPLE = (
    "version 1\n"
    "0\tm.map\t4\t3\t0\t1\t1\t2\t2.00000000\n"
    "7\tm.map\t4\t3\t1\t1\t3\t0\t3.41421356\n"
)


class TestParseScenario(unittest.TestCase):
    def test_basic(self):
        scens = parse_scenarios(SAMPLE, source="m.map.scen")
        self.assertEqual(len(scens), 2)
        sc = scens[0]
        self.assertEqual(sc.bucket, 0)
        self.assertEqual(sc.map_name, "m.map")
        self.assertEqual((sc.width, sc.height), (4, 3))
        self.assertEqual(sc.start, (0, 1))
        self.assertEqual(sc.goal, (1, 2))
        self.assertAlmostEqual(sc.optimal_distance, 2.0)
        self.assertEqual(sc.index, 0)
        self.assertEqual(scens[1].index, 1)

    def test_key_ignores_bucket(self):
        text = (
            "version 1\n"
            "0\tm.map\t4\t3\t1\t1\t2\t2\t1.41421356\n"
            "0\tm.map\t4\t3\t2\t2\t3\t2\t1.00000000\n"
        )
        a, b = parse_scenarios(text)
        self.assertNotEqual(a.key, b.key)

    def test_column_count(self):
        with self.assertRaises(ValueError):
            parse_scenarios("version 1\n0\tm.map\t4\t3\t0\t1\t1\t2\n")

    def test_missing_version(self):
        with self.assertRaises(ValueError):
            parse_scenarios(SAMPLE.splitlines()[1] + "\n")

    def test_accepts_space_separated(self):
        scens = parse_scenarios(
            "version 1\n0 m.map 4 3 0 1 1 2 2.0\n"
        )
        self.assertEqual(len(scens), 1)
        self.assertEqual(scens[0].start, (0, 1))


class TestRealScenarios(unittest.TestCase):
    def test_each_file_has_ten_scenarios(self):
        files = sorted(DATA_DIR.glob("*.scen"))
        self.assertEqual(len(files), 7)
        for path in files:
            scens = load_scenarios(path)
            self.assertEqual(len(scens), 10, msg=f"{path.name} does not have 10 scenarios")

    def test_endpoints_are_walkable(self):
        for path in sorted(DATA_DIR.glob("*.scen")):
            for map_name, scens in group_by_map(load_scenarios(path)).items():
                grid = load_movingai_map(DATA_DIR / map_name)
                for sc in scens:
                    sc.validate(grid=grid)

    def test_duplicate_bucket_is_expected(self):
        # Documents the data quirk: bucket is not unique, use .key/.index.
        scens = load_scenarios(DATA_DIR / "16room_000.map.scen")
        self.assertEqual(len({sc.bucket for sc in scens}), len(scens) - 1)


if __name__ == "__main__":
    unittest.main()
