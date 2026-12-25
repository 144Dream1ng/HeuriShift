import csv
import json
import unittest
from collections import Counter

import h5py

from bench_fast6 import OUT, summarize
from fast6 import METHODS, prepare
from gp6 import Pressure
from phase6 import DATA, ROOT, Heuristics, get_board


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class TestFast(unittest.TestCase):
    def test_all_validation_states(self):
        with h5py.File(DATA, "r") as f:
            for ds in f["validation"].values():
                board = get_board(json.loads(ds.attrs["metadata"]))
                ref = Pressure(Heuristics(board))
                fast, linear, gp, single = [prepare(board, m) for m in METHODS[3:]]
                for raw in ds[:]["key"]:
                    k = int(raw)
                    _, y, b = ref(k)
                    s = (y+b)*(b+1)
                    self.assertLess(s, 1024)
                    self.assertEqual(fast(k), y+y/1024)
                    self.assertEqual(linear(k), y+(y+2*b)/1024)
                    self.assertEqual(gp(k), y+s/1024)
                    self.assertEqual(single(k), y+(s if y==2 else y)/1024)

    def test_paired(self):
        runs = read(OUT/"runs.csv")
        old = read(ROOT/"results/phase6_gp/runs.csv")
        def key(r):
            return r["panel"], r["seed"], r["key"], r["distance"]
        controls = {(key(r),r["method"]):r for r in old if r["rep"]=="0"}
        starts = set(map(key,old))
        self.assertEqual(len(starts),176)
        self.assertEqual(Counter((key(r),r["method"],int(r["rep"])) for r in runs),
                         Counter((p,m,i) for p in starts for m in METHODS for i in range(5)))
        for r in runs:
            method = {"fast_h2":"H2","original":"random_gp","fast_gp":"random_gp"}.get(
                r["method"],r["method"])
            if (key(r),method) in controls:
                for field in ("path","expanded"):
                    self.assertEqual(r[field],controls[key(r),method][field])
            for name in ("setup_ms","search_ms","total_ms"):
                r[name] = float(r[name])
            self.assertAlmostEqual(r["total_ms"],r["setup_ms"]+r["search_ms"])
            for name in ("rep","expanded"):
                r[name] = int(r[name])
        self.assertEqual(read(OUT/"summary.csv"),
                         [{k:str(v) for k,v in r.items()} for r in summarize(runs)])
