from __future__ import annotations

import unittest

from pathfinding.metrics import mann_whitney_u, wilcoxon_signed_rank


class TestWilcoxon(unittest.TestCase):
    def test_identical_samples(self):
        r = wilcoxon_signed_rank([1, 2, 3, 4], [1, 2, 3, 4])
        self.assertEqual(r.p_value, 1.0)
        self.assertEqual(r.n, 0)

    def test_clear_difference(self):
        r = wilcoxon_signed_rank([1, 2, 3, 4, 5], [2, 3, 4, 5, 6])
        self.assertLess(r.p_value, 0.10)
        self.assertEqual(r.n, 5)
        self.assertIn("wilcoxon", r.method)

    def test_ties_do_not_crash(self):
        r = wilcoxon_signed_rank([1, 1, 1, 2], [0, 0, 1, 1])
        self.assertGreaterEqual(r.p_value, 0.0)
        self.assertLessEqual(r.p_value, 1.0)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            wilcoxon_signed_rank([1, 2], [1])


class TestMannWhitney(unittest.TestCase):
    def test_separated_samples(self):
        r = mann_whitney_u([1, 2, 3], [4, 5, 6])
        self.assertLess(r.p_value, 0.20)
        self.assertEqual(r.n, 6)
        self.assertIn("mann-whitney", r.method)

    def test_identical_samples(self):
        r = mann_whitney_u([1, 2, 3], [1, 2, 3])
        self.assertGreaterEqual(r.p_value, 0.0)
        self.assertLessEqual(r.p_value, 1.0)

    def test_empty_sample(self):
        with self.assertRaises(ValueError):
            mann_whitney_u([], [1, 2])


if __name__ == "__main__":
    unittest.main()
