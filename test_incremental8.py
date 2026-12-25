"""Differential tests: incremental8.search against the reference A* solver."""
import unittest

from fast6 import prepare
from incremental8 import search
from puzzle import Board, Vehicle
from solvers import Result, solve

METHODS = ("fast_gp", "fast_h2")


def make(target, *cars):
    """Build a 6x6 board; each car is (axis, lane, length, position)."""
    board = Board(6, [Vehicle("H", 2, 2), *(Vehicle(*car[:3]) for car in cars)])
    return board, board.encode((target, *(car[3] for car in cars)))


# Every case is solvable. Row 2 holds only the target.
CASES = {
    "already_solved": make(
        4, ("V", 0, 2, 1), ("V", 3, 3, 1)),
    "blocked_corridor": make(
        0, ("V", 3, 2, 1), ("V", 5, 2, 2)),
    # The vertical must drop to rows 3-5, so the row 5 car must move first.
    "length_three_vertical": make(
        0, ("V", 4, 3, 1), ("H", 5, 2, 3)),
    # The blocker is obstructed both above and below.
    "two_way_pressure": make(
        0, ("V", 3, 2, 2), ("H", 0, 2, 3), ("H", 4, 2, 2)),
    "vehicle_behind_target": make(
        2, ("V", 0, 2, 1), ("V", 5, 2, 1)),
    "shared_column": make(
        1, ("V", 4, 2, 0), ("V", 4, 2, 2), ("H", 5, 2, 4)),
    # The row 5 car must go right, then return after the target advances.
    "dense": make(
        0, ("V", 2, 3, 0), ("V", 3, 2, 2), ("V", 5, 3, 1),
        ("H", 0, 2, 3), ("H", 4, 2, 4), ("H", 5, 3, 0)),
}


class IncrementalDifferentialTest(unittest.TestCase):
    def assert_same_search(self, board, start, method):
        expected = solve(board, start, prepare(board, method), "A*")

        # Guard against an invalid or unsolved reference case.
        self.assertTrue(expected.path, "reference found no goal")
        self.assertEqual(expected.path[0], start)
        self.assertTrue(board.goal(expected.path[-1]))
        for a, b in zip(expected.path, expected.path[1:]):
            self.assertIn(b, board.neighbors(a))

        actual = search(board, start, method)
        self.assertIsInstance(actual, Result)
        self.assertEqual(actual.path, expected.path)
        self.assertEqual(actual.expanded, expected.expanded)
        return actual

    def test_starts_are_legal(self):
        for name, (board, start) in CASES.items():
            with self.subTest(case=name):
                board.render(start)  # Raises ValueError on overlap.

    def test_matches_reference(self):
        for name, (board, start) in CASES.items():
            for method in METHODS:
                with self.subTest(case=name, method=method):
                    self.assert_same_search(board, start, method)

    def test_matches_reference_one_move_away(self):
        # Slides are reversible, so these starts are solvable too.
        # Reusing each board also exposes state leaking between searches.
        for name, (board, start) in CASES.items():
            for near in board.neighbors(start):
                for method in METHODS:
                    with self.subTest(case=name, start=near, method=method):
                        self.assert_same_search(board, near, method)

    def test_solved_start_expands_nothing(self):
        board, start = CASES["already_solved"]
        self.assertTrue(board.goal(start))
        for method in METHODS:
            with self.subTest(method=method):
                result = self.assert_same_search(board, start, method)
                self.assertEqual(result.path, (start,))
                self.assertEqual(result.expanded, 0)

    def test_pressure_changes_while_h2_does_not(self):
        # Move only the last car, which is horizontal and off the exit row.
        for name in ("length_three_vertical", "two_way_pressure"):
            board, before = CASES[name]
            after = board.encode((*board.decode(before)[:-1], 0))
            with self.subTest(case=name):
                self.assertIn(after, board.neighbors(before))
                h2 = prepare(board, "fast_h2")
                gp = prepare(board, "fast_gp")
                self.assertEqual(h2(before), h2(after))
                self.assertNotEqual(gp(before), gp(after))
                for start in (before, after):
                    for method in METHODS:
                        self.assert_same_search(board, start, method)


if __name__ == "__main__":
    unittest.main()
