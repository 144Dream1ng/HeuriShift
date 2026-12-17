import csv
import json
import unittest

import h5py

from audit_h import DATA
from bench import ALGOS
from heuristics import Heuristics, NAMES
from pilot import read
from puzzle import canonical
from search import Reference, traverse
from six import ROOT, get_board
from solvers import solve


class SearchTests(unittest.TestCase):
    def test_slide_and_goal(self):
        b,k = canonical(6,[("H",2,2,0)])
        h = Heuristics(b)
        self.assertEqual([getattr(h,n)(k) for n in NAMES],[0,4,1,0,1])
        for n in NAMES:
            fn = getattr(h,n)
            self.assertEqual(fn(4),0)
            for a in ALGOS:
                self.assertEqual(solve(b,4,fn,a).expanded,0)
                # H1 admits the first DFS path under its initial bound of four.
                expected = (0,1,2,3,4) if (n,a)==("H1","IDA*") else (0,4)
                self.assertEqual(solve(b,k,fn,a).path,expected)

    def test_shared_blocker(self):
        b,k = canonical(6,[("H",2,2,0),("H",0,2,1),("H",0,2,3),
                            ("V",2,2,1),("V",3,2,1),("H",3,2,2)])
        h = Heuristics(b)
        self.assertEqual(len(Reference(b).solve(b.decode(k))[0])-1,4)
        self.assertEqual([getattr(h,n)(k) for n in NAMES],[0,4,3,5,5])

    def test_small_graph_exhaustive(self):
        b,k = canonical(5,[("H",2,2,3),("V",1,2,1),("V",2,2,2),("H",0,2,3)])
        keys,_ = traverse(b,[k])
        d,_ = traverse(b,[s for s in keys if b.goal(s)],keys)
        h = Heuristics(b)
        for s in keys:
            self.assertLessEqual(h.H2(s),d[s])
            for j in b.neighbors(s):
                self.assertLessEqual(abs(h.H2(s)-h.H2(j)),1)
            for a in ALGOS:
                for n in NAMES:
                    path = solve(b,s,getattr(h,n),a).path
                    self.assertEqual(path[0],s)
                    self.assertTrue(b.goal(path[-1]))
                    self.assertTrue(all(y in b.neighbors(x) for x,y in zip(path,path[1:])))
                    if n=="H0" or (a!="GBFS" and n=="H2"):
                        self.assertEqual(len(path)-1,d[s])

    def test_reopen_node_with_improved_cost(self):
        class Graph:
            @staticmethod
            def neighbors(k):
                return dict(S="ac",a="b",b="x",c="x",x="y",y="G")[k]
            @staticmethod
            def goal(k):
                return k=="G"
        for a in ("A*","IDA*"):
            res = solve(Graph(),"S",lambda k:3 if k=="c" else 0,a)
            self.assertEqual(res.path,tuple("ScxyG"))

    def test_unreachable(self):
        b,k = canonical(5,[("H",2,2,0),("V",2,3,0)])
        for a in ALGOS:
            self.assertFalse(solve(b,k,Heuristics(b).H2,a).path)


class ValidationResults(unittest.TestCase):
    def test_counterexamples(self):
        folder = ROOT/"results/phase3"
        with h5py.File(DATA) as f:
            for tag,r in read(folder/"counterexamples.json").items():
                ds = f["validation"][str(r["seed"])]
                b = get_board(json.loads(ds.attrs["metadata"]))
                fn = getattr(Heuristics(b),tag[:2])
                self.assertEqual(fn(r["key"]),r["h"])
                if tag.endswith("over"):
                    path,_ = Reference(b).solve(b.decode(r["key"]))
                    self.assertGreater(r["h"],len(path)-1)
                else:
                    self.assertIn(r["next_key"],b.neighbors(r["key"]))
                    self.assertGreater(r["h"],1+fn(r["next_key"]))

    def test_paired_runs(self):
        folder = ROOT/"results/phase3/benchmark"
        with (folder/"runs.csv").open(encoding="utf-8-sig") as stream:
            runs = list(csv.DictReader(stream))
        with (folder/"panel.csv").open(encoding="utf-8-sig") as stream:
            panel = list(csv.DictReader(stream))
        self.assertEqual(len(runs),len(panel)*15)
        self.assertEqual({(r["panel"],r["seed"],r["key"],r["algorithm"],r["h"]) for r in runs},
                         {(r["panel"],r["seed"],r["key"],a,n) for r in panel for a in ALGOS for n in NAMES})
        self.assertTrue(all(int(r["total_ns"])>=int(r["eval_ns"])>0 for r in runs))

    def test_h4_suboptimal_witnesses(self):
        examples = read(ROOT/"results/phase3/h4_failures.json")
        with h5py.File(DATA) as f:
            for algorithm in ("A*","IDA*"):
                r = examples[algorithm]
                ds = f["validation"][r["seed"]]
                b = get_board(json.loads(ds.attrs["metadata"]))
                gold,_ = Reference(b).solve(b.decode(r["key"]))
                path = solve(b,r["key"],Heuristics(b).H4,algorithm).path
                self.assertEqual(tuple(r["path"]),path)
                self.assertGreater(len(path),len(gold))
