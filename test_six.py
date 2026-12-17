import csv
import json
from random import Random
import unittest

import h5py
import numpy as np

from analyze_six import score_splits, split_groups
from pilot import read
from puzzle import canonical
from search import Reference
from six import ROOT, get_board
from verify_six import certify


class SixTests(unittest.TestCase):
    def test_certificate_rejects_bad_distances_and_missing_neighbors(self):
        b, _ = canonical(6, [("H", 2, 2, 4)])
        ref = Reference(b)
        valid = {(k,): int(k != 4) for k in range(5)}
        self.assertEqual(certify(ref, valid), 20)
        for wrong in ({(0,):2}, {(4,):1}, {(2,):0}):
            with self.assertRaises(ValueError):
                certify(ref, valid | wrong)
        del valid[(1,)]
        with self.assertRaises(KeyError):
            certify(ref, valid)

    def test_split_groups(self):
        groups = {i: (12 if i<10 else 1) for i in range(100)}
        for mode in (False, True):
            parts = split_groups(groups, Random(42), mode)
            self.assertEqual([len(p) for p in parts], [80, 10, 10])
            self.assertEqual(sorted(sum((list(p) for p in parts), [])), sorted(groups))
            if mode:
                self.assertEqual([sum(s < 10 for s in p) for p in parts], [8,1,1])
        self.assertEqual(score_splits(groups, 100, True)["all_three_ge12"],100)

    def test_saved_results(self):
        base = ROOT/"results"/"six"
        summary = read(base/"summary.json")
        with (base/"components.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(sum(int(r["states"]) for r in rows), summary["states"])
        self.assertEqual(len(rows), summary["components"])
        for d, num in summary["seed_groups_by_distance"].items():
            self.assertEqual(len({r["seed"] for r in rows if int(r["dmax"]) >= int(d)}), num)
        with h5py.File(base/"c26t2"/"states.h5") as f:
            ds = f["610084"]
            b = get_board(json.loads(ds.attrs["metadata"]))
            key = 8181610
            data = ds[:]
            self.assertEqual(int(data["distance"][np.searchsorted(data["key"],key)]),19)
            path, stats = Reference(b).solve(b.decode(key))
            self.assertEqual(len(path)-1,19)
            self.assertEqual(stats.expanded,7553)
