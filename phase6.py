"""Phase 6: exhaustive search of small linear expressions for A* tie breaking."""
import json
from itertools import product
from math import gcd
from random import Random
from statistics import mean

import h5py

from analyze_six import check, write_table
from audit_h import DATA
from bench import panel
from compare_ties import validate
from heuristics import Heuristics
from search import Reference
from six import ROOT, get_board
from solvers import solve

OUT = ROOT / "results/phase6"
H2 = (0, 1, 0, 0)
H4 = (0, 0, 0, 1)


def candidates():
    return [w for w in product(range(-1, 2), range(3), range(-1, 2), range(3))
            if gcd(*w) == 1 and (w[1] or w[3])]


def rank(h2, score):
    # Exact binary fraction. All four features are bounded by 36 on 6x6.
    if not -256 < score < 256:
        raise ValueError("tie score outside bounds")
    return h2 + (256 + score) / 1024


class CachedBoard:
    """Share graph and feature computations only within one training problem."""
    def __init__(self, board):
        self.goal = board.goal
        self.board = board
        self.edges = {}
        self.values = {}
        self.h = Heuristics(board)

    def neighbors(self, k):
        if k not in self.edges:
            self.edges[k] = tuple(self.board.neighbors(k))
        return self.edges[k]

    def features(self, k):
        if k not in self.values:
            h = self.h
            self.values[k] = h.H1(k), h.H2(k), h.H3(k), h.H4(k)
        return self.values[k]


def train(data):
    starts = [p for p in panel(data) if p["panel"] == "max"]
    totals = dict.fromkeys(candidates(), 0)
    for p in starts:
        board = CachedBoard(get_board(json.loads(data[str(p["seed"])].attrs["metadata"])))
        for w in totals:
            a, b, c, d = w

            def priority(k):
                x, y, z, t = board.features(k)
                return rank(y, a*x + b*y + c*z + d*t)

            r = solve(board, p["key"], priority, "A*")
            check(len(r.path) == p["distance"] + 1, "training path length")
            totals[w] += r.expanded
    order = sorted(totals, key=lambda w: (totals[w], sum(map(abs, w)), w))
    write_table(OUT/"training.csv", [dict(weights=w, n=len(starts), expanded=totals[w])
                                     for w in order])
    return order[0]


def scorer(h, w):
    a, b, c, d = w

    def priority(k):
        y = h.H2(k)
        return rank(y, b*y + (a*h.H1(k) if a else 0) +
                    (c*h.H3(k) if c else 0) + (d*h.H4(k) if d else 0))

    return priority


def evaluate(data, winner):
    rng = Random(700000)
    runs = []
    for p in panel(data):
        board = get_board(json.loads(data[str(p["seed"])].attrs["metadata"]))
        ref = Reference(board)
        h = Heuristics(board)
        methods = [("H2", scorer(h, H2)), ("H4", scorer(h, H4)),
                   ("learned", scorer(h, winner))]
        for rep in range(3):
            rng.shuffle(methods)
            for name, fn in methods:
                r = solve(board, p["key"], fn, "A*")
                check(validate(board, ref, p["key"], p["distance"], r.path) == 0,
                      "validation path")
                runs.append(dict(**p, method=name, rep=rep, expanded=r.expanded,
                                 ms=r.total_ns/1e6, path=json.dumps(r.path)))
    write_table(OUT/"runs.csv", runs)
    summary = []
    for tag in ("max", "random"):
        for name in ("H2", "H4", "learned"):
            group = [r for r in runs if r["panel"] == tag and r["method"] == name]
            summary.append(dict(panel=tag, method=name, n=len(group)//3,
                                expanded=mean(r["expanded"] for r in group),
                                ms=mean(r["ms"] for r in group)))
    write_table(OUT/"summary.csv", summary)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with h5py.File(DATA, "r") as f:
        winner = train(f["train"])
        print(winner, flush=True)
        evaluate(f["validation"], winner)
