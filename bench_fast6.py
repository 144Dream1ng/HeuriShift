"""Paired timings from heuristic setup through A* return."""
import json
from random import Random
from statistics import mean, median
from time import perf_counter_ns

import h5py

from fast6 import METHODS, prepare
from phase6 import ROOT, DATA, Reference, check, get_board, panel, solve, validate, write_table

OUT = ROOT/"results/phase6_fast"


def summarize(rows):
    for tag in ("max", "random"):
        group = [r for r in rows if r["panel"] == tag]
        base = {r["seed"]: r["expanded"] for r in group if r["method"]=="H4"}
        for method in METHODS:
            part = [r for r in group if r["method"] == method]
            diff = [r["expanded"]-base[r["seed"]] for r in part if not r["rep"]]
            yield dict(panel=tag, method=method, n=len(diff),
                       expanded=mean(r["expanded"] for r in part),
                       setup_ms=mean(r["setup_ms"] for r in part),
                       search_ms=mean(r["search_ms"] for r in part),
                       total_ms=mean(r["total_ms"] for r in part),
                       median_ms=median(r["total_ms"] for r in part),
                       fewer=sum(x<0 for x in diff), same=diff.count(0), more=sum(x>0 for x in diff))


def run(data):
    rng = Random(720000)
    rows = []
    for p in panel(data):
        board = get_board(json.loads(data[str(p["seed"])].attrs["metadata"]))
        ref = Reference(board)
        seen = {}
        for rep in range(5):
            for method in rng.sample(METHODS, len(METHODS)):
                start = perf_counter_ns()
                fn = prepare(board, method)
                ready = perf_counter_ns()
                r = solve(board, p["key"], fn, "A*")
                end = perf_counter_ns()
                del fn
                check(validate(board, ref, p["key"], p["distance"], r.path)==0, "path")
                signature = r.path, r.expanded
                check(seen.setdefault(method, signature)==signature, "repeat drift")
                rows.append(dict(**p, method=method, rep=rep, expanded=r.expanded,
                                 setup_ms=(ready-start)/1e6, search_ms=(end-ready)/1e6,
                                 total_ms=(end-start)/1e6, path=json.dumps(r.path)))
            check(seen["original"]==seen["fast_gp"] and seen["H2"]==seen["fast_h2"],
                  "compiled score changed search")
    OUT.mkdir(parents=True, exist_ok=True)
    write_table(OUT/"runs.csv", rows)
    write_table(OUT/"summary.csv", list(summarize(rows)))


if __name__ == "__main__":
    with h5py.File(DATA, "r") as f:
        run(f["validation"])
