import unittest
from math import sqrt
from phase5_summary import summarize
from neural_search import rows
from compare_ties import P


class TestSummary(unittest.TestCase):
    def setUp(self):
        self.s = rows(P/"selected.csv")
        self.r = rows(P/"astar_summary.csv")

    def test_pairs(self):
        for selected,runs in [(self.s,self.r[:-1]), (self.s,self.r+self.r[:1]),
                              (self.s+[dict(self.s[0],complexity="1000")],self.r),
                              (self.s,[dict(self.r[0],puzzles="0")]+self.r[1:])]:
            with self.assertRaises(ValueError):
                summarize(selected,runs)

    def test_statistics(self):
        summary = summarize(self.s,self.r)
        self.assertEqual(len(summary),12)
        for r in summary:
            self.assertEqual(r["n_seeds"],5)
            group = [x for x in self.r if all(x[k]==r[k] for k in ("view","target","panel"))]
            for name,sd,values in [
                ("mean_optimal","sd_optimal",[int(x["optimal"]) for x in group]),
                ("expanded_per_puzzle","sd_expanded_per_puzzle",[int(x["expanded"])/88 for x in group]),
                ("mean_ms","sd_ms",[float(x["mean_ms"]) for x in group])]:
                avg = sum(values)/5
                self.assertAlmostEqual(r[name],avg)
                self.assertAlmostEqual(r[sd],sqrt(sum((x-avg)**2 for x in values)/4))
