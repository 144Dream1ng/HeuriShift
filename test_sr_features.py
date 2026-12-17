import unittest

import numpy as np

from puzzle import canonical
from sr_features import features


class SrFeaturesTests(unittest.TestCase):
    def test_shape_dtype_and_zero_pad(self):
        b, k = canonical(5, [("H", 2, 2, 1)])
        v = features(b, k)
        self.assertEqual(v.shape, (79,))
        self.assertEqual(v.dtype, np.float32)
        self.assertTrue(np.all(v[4:72] == 0))

    def test_target_first_and_sorted_others(self):
        b, k = canonical(5, [("H", 2, 2, 1), ("V", 1, 2, 0), ("V", 3, 2, 3)])
        v = features(b, k)
        np.testing.assert_allclose(v[:4], [1, 2, 1, 2], rtol=1e-6)
        np.testing.assert_allclose(v[4:8], [1, 0, 0, 2], rtol=1e-6)
        np.testing.assert_allclose(v[8:12], [3, 3, 0, 2], rtol=1e-6)

    def test_no_blockers(self):
        b, k = canonical(5, [("H", 2, 2, 1)])
        v = features(b, k)
        np.testing.assert_allclose(v[72:79], [2, 0, 0, 0, 2 / 25, 0, 1], rtol=1e-5)

    def test_vertical_blocker_features(self):
        b, k = canonical(5, [("H", 2, 2, 0), ("V", 2, 2, 1)])
        v = features(b, k)
        np.testing.assert_allclose(v[72:79], [3, 1, 0, 1, 4 / 25, 1, 1], rtol=1e-5)

    def test_goal_state_full_features(self):
        b, k = canonical(5, [("H", 2, 2, 3)])
        self.assertTrue(b.goal(k))
        v = features(b, k)
        self.assertEqual(v.shape, (79,))
        np.testing.assert_allclose(v[72:76], [0, 0, 0, 0], rtol=1e-6)
        np.testing.assert_allclose(v[76], 2 / 25, rtol=1e-5)

    def test_displacement_both_directions(self):
        b, k = canonical(7, [("H", 3, 2, 0), ("V", 2, 3, 2)])
        v = features(b, k)
        self.assertEqual(v[73], 1.0)
        self.assertEqual(v[75], 2.0)


if __name__ == "__main__":
    unittest.main()