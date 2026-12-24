import math
import unittest

from compare_ties import identity, priority, validate


class TestTies(unittest.TestCase):
    def test_order(self):
        for g in (0, 1, 20, 10000):
            for lower in range(20):
                values = [g + priority(lower, x) for x in (-1, 0, .1, 1, 10, 1e300)]
                self.assertEqual(values, sorted(values))
                self.assertEqual(values[0], g + lower)
                self.assertLess(values[-1], g + lower + 1)
                self.assertLess(values[2], values[3])

    def test_nonfinite(self):
        for x in (math.inf, -math.inf, math.nan):
            with self.assertRaises(ValueError):
                priority(1, x)

    def test_distinct_panels(self):
        row = dict(key="2", seed="5", distance="1")
        self.assertNotEqual(identity(dict(row, panel="max")), identity(dict(row, panel="random")))

    def test_reject_jump(self):
        class Line:
            goal = staticmethod(lambda k: k == 3)
            decode = staticmethod(int)
            neighbors = staticmethod(lambda k: (k + 1,))
        b = Line()
        self.assertEqual(validate(b, b, 1, 2, [1, 2, 3]), 0)
        with self.assertRaises(ValueError):
            validate(b, b, 1, 2, [1, 3, 3])

