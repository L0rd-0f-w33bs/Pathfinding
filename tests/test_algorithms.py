"""Algorithm interface and behaviour tests.

All four registered algorithms (A*, Theta*, JPS, ACO) are implemented, so the
behaviour tests are active.
"""

from __future__ import annotations

import unittest

from tests import DATA_DIR

from pathfinding.algorithms import ALGORITHMS, AStar, JPS, ThetaStar, AntColony, make_algorithm
from pathfinding.algorithms.base import SearchAlgorithm, SearchResult, Timer
from pathfinding.grid import parse_movingai_map

OPEN = parse_movingai_map("type octile\nheight 3\nwidth 4\nmap\n....\n....\n....\n")


class TestInterface(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(set(ALGORITHMS), {"astar", "thetastar", "jps", "aco"})

    def test_make_algorithm(self):
        self.assertIsInstance(make_algorithm("astar"), AStar)
        self.assertIsInstance(make_algorithm("jps"), JPS)
        self.assertIsInstance(make_algorithm("thetastar"), ThetaStar)
        self.assertIsInstance(make_algorithm("aco"), AntColony)
        with self.assertRaises(ValueError):
            make_algorithm("dijkstra")

    def test_names_and_flags(self):
        self.assertEqual(AStar().name, "astar")
        self.assertEqual(ThetaStar().name, "thetastar")
        self.assertEqual(JPS().name, "jps")
        self.assertEqual(AntColony().name, "aco")
        self.assertFalse(AStar().stochastic)
        self.assertFalse(ThetaStar().stochastic)
        self.assertFalse(JPS().stochastic)
        self.assertTrue(AntColony().stochastic)

    def test_theta_star_heuristic_is_fixed_to_euclidean(self):
        theta = ThetaStar()
        self.assertEqual(theta.heuristic_name, "euclidean")
        with self.assertRaises(TypeError):
            ThetaStar(heuristic="octile")

    def test_all_are_search_algorithms(self):
        for cls in ALGORITHMS.values():
            self.assertTrue(issubclass(cls, SearchAlgorithm))

    def test_endpoint_validation(self):
        algo = AStar()
        self.assertIsNone(algo.check_endpoints(OPEN, (0, 0), (3, 2)))
        self.assertIsNotNone(algo.check_endpoints(OPEN, (-1, 0), (3, 2)))
        g = parse_movingai_map("type octile\nheight 1\nwidth 3\nmap\n.@.\n")
        self.assertIsNotNone(algo.check_endpoints(g, (0, 0), (1, 0)))

    def test_reconstruct_path(self):
        parent = {(0, 0): None, (1, 0): (0, 0), (1, 1): (1, 0)}
        self.assertEqual(
            AStar.reconstruct_path(parent, (0, 0), (1, 1)),
            [(0, 0), (1, 0), (1, 1)],
        )
        self.assertEqual(SearchAlgorithm.reconstruct_path({(0, 0): None}, (0, 0), (0, 0)),
                         [(0, 0)])

    def test_result_defaults(self):
        r = SearchResult(algorithm="x", success=False)
        self.assertFalse(r.success)
        self.assertEqual(r.path, [])
        self.assertEqual(r.path_len, 0)

    def test_timer(self):
        with Timer() as t:
            pass
        self.assertGreaterEqual(t.elapsed_ms, 0.0)

    def test_data_dir_exists(self):
        self.assertTrue((DATA_DIR / "8room_000.map").is_file())


class TestSearchBehavior(unittest.TestCase):
    """Behaviour tests shared by the registered algorithms."""

    def test_theta_star_not_worse_than_astar(self):
        from pathfinding.scenario import load_scenarios
        from pathfinding.grid import load_movingai_map

        grid = load_movingai_map(DATA_DIR / "8room_000.map")
        for sc in load_scenarios(DATA_DIR / "8room_000.map.scen")[:3]:
            a = AStar().solve(grid, sc.start, sc.goal)
            t = ThetaStar().solve(grid, sc.start, sc.goal)
            self.assertLessEqual(t.cost, a.cost + 1e-6)

    def test_jps_matches_astar_cost(self):
        res = JPS().solve(OPEN, (0, 0), (3, 2))
        self.assertTrue(res.success)
        self.assertAlmostEqual(res.cost, AStar().solve(OPEN, (0, 0), (3, 2)).cost)

    def test_aco_returns_valid_path(self):
        res = AntColony().solve(OPEN, (0, 0), (3, 2))
        self.assertTrue(res.success)
        self.assertEqual(res.path[0], (0, 0))
        self.assertEqual(res.path[-1], (3, 2))

    def test_theta_star_corner_cutting_is_forbidden(self):
        """The 2x2 blocked corner must force the two-step legal route."""
        from pathfinding.validation import validate_any_angle_path

        grid = parse_movingai_map(
            "type octile\nheight 2\nwidth 2\nmap\n"
            "..\n"
            "@.\n"
        )
        res = ThetaStar().solve(grid, (0, 0), (1, 1))
        self.assertTrue(res.success)
        self.assertAlmostEqual(res.cost, 2.0)
        ok, reason, cost = validate_any_angle_path(grid, res.path, (0, 0), (1, 1))
        self.assertTrue(ok, reason)
        self.assertAlmostEqual(cost, 2.0)


class TestAStarBehavior(unittest.TestCase):
    def test_astar_straight(self):
        res = AStar().solve(OPEN, (0, 0), (3, 0))
        self.assertTrue(res.success)
        self.assertAlmostEqual(res.cost, 3.0)

    def test_astar_start_equals_goal(self):
        res = AStar().solve(OPEN, (1, 1), (1, 1))
        self.assertTrue(res.success)
        self.assertEqual(res.cost, 0.0)
        self.assertEqual(res.path, [(1, 1)])

    def test_astar_matches_movingai_optimum(self):
        from pathfinding.scenario import load_scenarios
        from pathfinding.grid import load_movingai_map

        grid = load_movingai_map(DATA_DIR / "8room_000.map")
        for sc in load_scenarios(DATA_DIR / "8room_000.map.scen"):
            res = AStar().solve(grid, sc.start, sc.goal)
            self.assertTrue(res.success)
            self.assertAlmostEqual(res.cost, sc.optimal_distance, places=5)


if __name__ == "__main__":
    unittest.main()
