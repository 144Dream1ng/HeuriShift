"""Differential tests: native9.search against incremental8 fast_h2."""
from random import Random
import unittest

import native9
from incremental8 import search as reference_search
from solvers import Result
from test_incremental8 import CASES

MODES = ("heap", "bucket")
WALKS = 4
STEPS = 12


def walk(board, start, seed):
    """Yield states of a seeded walk, preferring new, unsolved states."""
    rng = Random(seed)
    key, seen = start, {start}
    for _ in range(STEPS):
        near = list(board.neighbors(key))
        fresh = [k for k in near if k not in seen and not board.goal(k)]
        key = rng.choice(fresh or near)
        seen.add(key)
        yield key


class NativeDifferentialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not native9.available():
            raise unittest.SkipTest("native9 is unavailable")

    def assert_same_search(self, board, start, modes=MODES):
        expected = reference_search(board, start, "fast_h2")
        self.assertTrue(expected.path, "reference found no goal")
        self.assertEqual(expected.path[0], start)
        self.assertTrue(board.goal(expected.path[-1]))
        for a, b in zip(expected.path, expected.path[1:]):
            self.assertIn(b, board.neighbors(a))
        for mode in modes:
            with self.subTest(start=start, mode=mode):
                actual = native9.search(board, start, mode)
                self.assertIsInstance(actual, Result)
                self.assertEqual(actual.path, expected.path)
                self.assertEqual(actual.expanded, expected.expanded)

    def test_cases(self):
        for name, (board, start) in CASES.items():
            with self.subTest(case=name):
                self.assert_same_search(board, start)

    def test_neighbor_walks(self):
        # Slides are reversible, so every walked state stays solvable.
        for name, (board, start) in CASES.items():
            samples = {key for i in range(WALKS)
                       for key in walk(board, start, f"{name}:{i}")}
            for key in sorted(samples):
                with self.subTest(case=name):
                    self.assert_same_search(board, key)

    def test_repeated_calls_are_independent(self):
        # Interleave boards and modes to expose state leaking between calls.
        for modes in (MODES, MODES[::-1], MODES):
            for board, start in CASES.values():
                self.assert_same_search(board, start, modes)


if __name__ == "__main__":
    unittest.main()
