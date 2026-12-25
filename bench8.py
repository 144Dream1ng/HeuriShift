"""Development benchmark only. Never load the Phase 7 test group."""
import json
from random import Random
from statistics import mean, median
from time import perf_counter_ns

import h5py

from fast6 import prepare
from incremental8 import search
from phase6 import ROOT, DATA, check, get_board, panel, write_table
from solvers import Result, best_first

OUT = ROOT/"results/incremental8"
METHODS = ("base_h2","base_gp","inc_h2","inc_gp_full","inc_gp")


def run_one(board, start, name):
    method = "fast_h2" if name.endswith("h2") else "fast_gp"
    if name.startswith("base"):
        result = Result()
        fn = prepare(board, method)
        best_first(board, start, fn, result, True)
        result.calls = None
        return result
    return search(board,start,method,reuse=name!="inc_gp_full")


def summarize(rows):
    for tag in ("max","random"):
        for name in METHODS:
            base = "base_h2" if name.endswith("h2") else "base_gp"
            group = [r for r in rows if r["panel"]==tag]
            sums = {}
            for r in group:
                k = r["method"], r["seed"]
                sums[k] = sums.get(k,0)+r["ns"]
            runs = [r for r in group if r["method"]==name and r["rep"]==0]
            seeds = [r["seed"] for r in runs]
            ms = [sums[name,s]/5e6 for s in seeds]
            ref = [sums[base,s]/5e6 for s in seeds]
            yield dict(panel=tag,method=name,n=len(ms),avg_ms=mean(ms),median_ms=median(ms),
                       reduction_pct=100*(1-mean(ms)/mean(ref)),faster=sum(a<b for a,b in zip(ms,ref)),
                       expanded=mean(r["expanded"] for r in runs),calls=mean(r["calls"] for r in runs) if name.startswith("inc") else None)


def main():
    rng = Random(810000)
    rows = []
    with h5py.File(DATA,"r") as f:
        train = f["train"]
        for p in panel(train)[:4]:
            b = get_board(json.loads(train[str(p["seed"])].attrs["metadata"]))
            for name in METHODS:
                run_one(b,p["key"],name)
        data = f["validation"]
        for p in panel(data):
            b = get_board(json.loads(data[str(p["seed"])].attrs["metadata"]))
            seen = {}
            for rep in range(5):
                for name in rng.sample(METHODS,len(METHODS)):
                    begin = perf_counter_ns()
                    r = run_one(b,p["key"],name)
                    elapsed = perf_counter_ns()-begin
                    sig = r.expanded,r.path
                    check(len(r.path)==p["distance"]+1 and b.goal(r.path[-1]),"distance")
                    check(seen.setdefault(name,sig)==sig,"drift")
                    rows.append(dict(**p,method=name,rep=rep,ns=elapsed,calls=r.calls,
                                     expanded=r.expanded,path=json.dumps(r.path)))
                check(seen["base_h2"]==seen["inc_h2"],"H2 mismatch")
                check(seen["base_gp"]==seen["inc_gp"]==seen["inc_gp_full"],"GP mismatch")
    OUT.mkdir(exist_ok=True)
    write_table(OUT/"runs.csv",rows)
    write_table(OUT/"summary.csv",list(summarize(rows)))


if __name__ == "__main__":
    main()
