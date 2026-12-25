import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from analyze7 import analyze, interval, verify
from phase7 import DATA, measure


class EvaluationTests(unittest.TestCase):
    def test_interval(self):
        for d in ([1.0]*20, [1,2], list(range(25)), [0.0]*15+[1.0]):
            a, b = interval(d), verify(d)
            self.assertEqual(a[0],b[0])
            if b[1] is None:
                self.assertEqual(a[1:], (None,None))
            else:
                np.testing.assert_allclose(a[1:], b[1:])
                self.assertAlmostEqual(sum(a[1:]),24.,places=0)

    def test_rehearsal(self):
        with TemporaryDirectory() as tmp, h5py.File(DATA,"r") as f:
            folder = Path(tmp)/"preview"
            measure(f,folder,False)
            self.assertEqual(analyze(folder)["n"],6)
            with self.assertRaises(ValueError):
                measure(f,folder,False)
