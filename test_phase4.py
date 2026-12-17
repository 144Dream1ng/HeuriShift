import json
from pathlib import Path
import unittest

import h5py
import numpy as np

from audit_h import DATA
from dataset import make_channels
from neural_search import BASE, Neural, rows, session_for
from pilot import read
from six import ROOT,get_board


class PhaseFour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = ROOT/"results/phase4"
        cls.session = session_for(cls.folder)

    def test_inputs_and_goal(self):
        with h5py.File(DATA) as f:
            for ds in f["validation"].values():
                b = get_board(json.loads(ds.attrs["metadata"]))
                x = Neural(b,self.session)
                data = ds[:]
                keys = data["key"][::max(1,len(data)//10)]
                original = make_channels(b,keys)
                for k,board in zip(keys.tolist(),original):
                    np.testing.assert_array_equal(x.encode(k)[0],board)
                    self.assertGreaterEqual(x(k),0)
                self.assertEqual(x(int(data["key"][data["distance"]==0][0])),0)

    def test_best_epoch(self):
        history = rows(self.folder/"training.csv")
        self.assertEqual(len(history),read(self.folder/"plan.json")["epochs"])
        best = min(history,key=lambda row:float(row["val_mse"]))
        self.assertEqual(int(best["epoch"]),read(self.folder/"best.json")["epoch"])

    def test_metrics(self):
        accuracy = rows(self.folder/"accuracy.csv")
        references = {r["h"]:r for r in rows(BASE.parent/"audit.csv")}
        for r in accuracy:
            if r["scope"]!="all":
                continue
            self.assertEqual(int(r["states"]),631923)
            if r["h"] in references:
                self.assertAlmostEqual(float(r["mae"]),float(references[r["h"]]["mae"]))
        witness = read(self.folder/"consistency.json")
        self.assertEqual(witness["edges"],7442992)
        with h5py.File(DATA) as f:
            r = witness["witnesses"]["over"]
            b = get_board(json.loads(f["validation"][r["seed"]].attrs["metadata"]))
            self.assertGreater(Neural(b,self.session)(r["key"]),r["d"])

    def test_matched_cases(self):
        runs = rows(self.folder/"runs.csv")
        self.assertEqual(len(runs),528)
        expected = {(r["panel"],r["seed"],r["key"],r["algorithm"],r["distance"])
                    for r in rows(BASE/"runs.csv") if r["h"]=="H4"}
        self.assertEqual(expected,{(r["panel"],r["seed"],r["key"],r["algorithm"],r["distance"])
                                   for r in runs})
        for r in runs:
            self.assertEqual(len(json.loads(r["path"]))-1,int(r["length"]))
            self.assertEqual(int(r["optimal"]),int(r["length"]==r["distance"]))
            self.assertTrue(0<int(r["eval_ns"])<=int(r["total_ns"]))
