import csv
import unittest
from collections import Counter

import h5py

from gp6 import OUT, DATA, ROOT, Pressure, Heuristics, compile_tree, get_board, json, priority
from puzzle import Board, Vehicle


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class GPTests(unittest.TestCase):
    def test_behind(self):
        board = Board(6, [Vehicle("H",2,2), Vehicle("H",2,2), Vehicle("V",4,2)])
        self.assertEqual(Pressure(Heuristics(board))(board.encode([2,0,1])), (2,2,0))

    def test_order(self):
        for i in range(6):
            self.assertLess(priority(i,10**9),priority(i+1,-10**9))
        self.assertEqual(compile_tree(("*", ("+", "B", "Y"), ("+", "B", 1)))((4,2,3)),20)

    def test_validation_h2(self):
        with h5py.File(DATA,"r") as f:
            for ds in f["validation"].values():
                h = Heuristics(get_board(json.loads(ds.attrs["metadata"])))
                pressure = Pressure(h)
                for key in ds[:]["key"]:
                    k = int(key)
                    self.assertEqual(pressure(k)[1], h.H2(k))

    def test_replay(self):
        def key(r):
            return r["seed"], r["panel"], r["key"], r["method"], r["rep"]
        old = {key(r): r for r in rows(ROOT/"results/phase6/runs.csv") if r["method"]!="learned"}
        runs = rows(OUT/"runs.csv")
        self.assertEqual(len(set(map(key,runs))), 176*4*3)
        self.assertEqual(Counter(r["method"] for r in runs),
                         dict.fromkeys(["H2","H4","seeded","random_gp"], 528))
        for r in runs:
            if r["method"] in ("H2","H4"):
                control = old[key(r)]
                for field in ("expanded","path"):
                    self.assertEqual(control[field], r[field])
            self.assertEqual(len(json.loads(r["path"])), 1+int(r["distance"]))
