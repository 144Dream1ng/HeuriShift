import csv
import itertools
import unittest

import numpy as np
from statistics import mean

from stats6 import SOURCE, OUT, bca, aggregate, analyze, holm, sign_p


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class PairedTests(unittest.TestCase):
    def test_sign_exact(self):
        for n in range(9):
            outcomes = list(itertools.product((-1, 1), repeat=n))
            for wins in range(n+1):
                extreme = sum(abs(sum(o)) >= abs(2*wins-n) for o in outcomes)
                self.assertEqual(sign_p(wins,n-wins), extreme/len(outcomes))

    def test_bca(self):
        x = np.arange(-4,5)
        np.testing.assert_allclose(bca(x,x), [-3.8,3.8])
        self.assertEqual(bca(x*0,x*0), (0,0))

    def test_holm(self):
        rows = [dict(p=p) for p in (.04, .01, .011, 1.)]
        holm(rows)
        self.assertEqual([r["holm"] for r in rows], [.08,.04,.04,1.])

    def test_bad_pairs(self):
        rows = read(SOURCE/"runs.csv")
        for bad in (rows[:-1], rows+[rows[0]], [dict(rows[0], key="-1")]+rows[1:],
                    [dict(rows[0], total_ms="nan")]+rows[1:]):
            with self.assertRaises(ValueError):
                aggregate(bad)

    def test_replay(self):
        stats, pairs = analyze(read(SOURCE/"runs.csv"))
        for data, name in ((stats,"summary"), (pairs,"paired")):
            self.assertEqual(read(OUT/(name+".csv")),
                             [{k:str(v) for k,v in r.items()} for r in data])
        original = {(r["panel"],r["method"]):r for r in read(SOURCE/"summary.csv")}
        for row in stats:
            p,m,j = row["panel"],row["method"],row["metric"]
            self.assertAlmostEqual(row["avg"],float(original[p,m][j])-float(original[p,"fast_h2"][j]))
            d = [float(r["delta"]) for r in pairs if (r["panel"],r["method"],r["metric"])==(p,m,j)]
            self.assertEqual(len(d),88)
            self.assertAlmostEqual(row["loo_max"],mean(sorted(d)[1:]))
            self.assertAlmostEqual(row["loo_min"],mean(sorted(d)[:-1]))

