import csv
import json
import unittest

import h5py

from bench8 import DATA, OUT, ROOT, METHODS, get_board, prepare
from incremental8 import prepare_gp


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class IncrementalAudit(unittest.TestCase):
    def test_all_validation_scores(self):
        with h5py.File(DATA,"r") as f:
            for ds in f["validation"].values():
                b = get_board(json.loads(ds.attrs["metadata"]))
                score, ref = prepare_gp(b), prepare(b,"fast_gp")
                for raw in ds[:]["key"]:
                    k = int(raw)
                    full = sum(m[p] for m,p in zip(b.masks,b.decode(k)))
                    self.assertEqual(score(k,full,k%5)[0], ref(k)*1024)

    def test_saved_paths(self):
        def identity(r):
            return r["panel"],r["seed"],r["key"],r["distance"]
        old = {(identity(r),r["method"]):(r["expanded"],r["path"])
               for r in read(ROOT/"results/phase6_fast/runs.csv") if r["rep"]=="0"}
        expected = {(p,m,str(i)) for p,_ in old for m in METHODS for i in range(5)}
        for r in read(OUT/"runs.csv"):
            m = r["method"]
            expected.remove((identity(r),m,r["rep"]))
            self.assertGreater(int(r["ns"]),0)
            ref = "fast_h2" if m.endswith("h2") else "fast_gp"
            self.assertEqual((r["expanded"],r["path"]), old[identity(r),ref])
        self.assertFalse(expected)
