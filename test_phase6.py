"""Cross-check Phase 6 with Phase 5 controls and check repeated paths."""
import csv
import json
import h5py
import unittest
from collections import Counter

from phase6 import OUT, ROOT, DATA, candidates, rank


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def key(r):
    return tuple(r[k] for k in ("panel", "seed", "key", "distance"))


class Phase6(unittest.TestCase):
    def test_split(self):
        with h5py.File(DATA, "r") as f:
            train, val = f["train"], f["validation"]
            self.assertTrue(set(train).isdisjoint(val))
            def signatures(group):
                for ds in group.values():
                    m = json.loads(ds.attrs["metadata"])
                    yield json.dumps(m["cars"], sort_keys=True), m["min_key"]
            self.assertTrue(set(signatures(train)).isdisjoint(signatures(val)))

    def test_priority(self):
        for h in range(36):
            self.assertLess(rank(h, 255), rank(h+1, -255))
            self.assertLess(rank(h, -1), rank(h, 0))
        with self.assertRaises(ValueError):
            rank(2, 256)

    def test_control_replay(self):
        training = read_csv(OUT/"training.csv")
        self.assertCountEqual([r["weights"] for r in training], list(map(str, candidates())))
        self.assertEqual(int(training[0]["expanded"]), min(int(r["expanded"]) for r in training))
        old = {(key(r), r["method"][8:]): r for r in read_csv(ROOT/"results/phase5/tie_runs.csv")
               if r["method"] in ("H2_then_H2", "H2_then_H4")}
        runs = read_csv(OUT/"runs.csv")
        starts = {k for k, _ in old}
        self.assertEqual(len(starts), 176)
        self.assertEqual(Counter((key(r), r["method"], r["rep"]) for r in runs),
                         Counter((k, m, str(i)) for k in starts
                                 for m in ("H2", "H4", "learned") for i in range(3)))
        seen = {}
        for r in runs:
            pair = key(r), r["method"]
            ref = old.get(pair, seen.setdefault(pair, r))
            if r["method"] == "learned" and training[0]["weights"] == "(0, 0, 0, 1)":
                ref = old[key(r), "H4"]
            self.assertEqual((r["expanded"], r["path"]), (ref["expanded"], ref["path"]))


if __name__ == "__main__":
    unittest.main()


