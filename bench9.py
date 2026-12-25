"""Matched H2 implementations. Includes Python-to-C conversion and result copying."""
import json
from random import Random
from statistics import mean, median
from time import perf_counter_ns

import h5py
import numpy as np

import incremental8
import native9
from phase6 import DATA, ROOT, Reference, check, get_board, panel, validate, write_table

OUT = ROOT/"results/native9"
METHODS = ("python","heap","bucket")
REPS = 9


def run(b, k, m):
    if m=="python":
        return incremental8.search(b,k,"fast_h2")
    return native9.search(b,k,m)


def board(data,p):
    return get_board(json.loads(data[str(p["seed"])].attrs["metadata"]))


def summarize(rows):
    draws = np.random.default_rng(910001).integers(88,size=(20000,88))
    for tag in ("max","random"):
        groups = {}
        for r in rows:
            if r["panel"]==tag:
                groups.setdefault((r["seed"],r["method"]),[]).append(r["ns"])
        seeds = sorted({s for s,m in groups})
        check(len(seeds)==88 and all(len(g)==REPS for g in groups.values()),"pairs")
        times = {m:np.array([mean(groups[s,m]) for s in seeds])/1e6 for m in METHODS}
        for a,b in (("python","bucket"),("heap","bucket"),("python","heap")):
            old,new = times[a],times[b]
            lo,hi = np.quantile((new-old)[draws].mean(1),[.025,.975])
            yield dict(panel=tag,base=a,candidate=b,n=len(seeds),base_ms=old.mean(),
                       candidate_ms=new.mean(),speedup=old.mean()/new.mean(),
                       median_ratio=median(old/new),faster=int(sum(new<old)),
                       delta_lo_ms=lo,delta_hi_ms=hi)


def main():
    rng = Random(910000)
    rows, paths = [], []
    with h5py.File(DATA,"r") as f:
        train = f["train"]
        for p in panel(train)[:10]:
            b = board(train,p)
            for m in METHODS:
                run(b,p["key"],m)
        data = f["validation"]
        for p in panel(data):
            b = board(data,p)
            ref = Reference(b)
            expected = None
            for rep in range(REPS):
                for m in rng.sample(METHODS,3):
                    start = perf_counter_ns()
                    r = run(b,p["key"],m)
                    ns = perf_counter_ns()-start
                    if expected is None:
                        check(validate(b,ref,p["key"],p["distance"],r.path)==0,"path")
                        expected = r.path,r.expanded,r.calls
                        paths.append(dict(**p,expanded=r.expanded,path=json.dumps(r.path)))
                    check(expected==(r.path,r.expanded,r.calls),"mismatch")
                    rows.append(dict(**p,method=m,rep=rep,ns=ns,expanded=r.expanded))
    OUT.mkdir(exist_ok=True)
    write_table(OUT/"paths.csv",paths)
    write_table(OUT/"runs.csv",rows)
    write_table(OUT/"summary.csv",list(summarize(rows)))


if __name__ == "__main__":
    main()
