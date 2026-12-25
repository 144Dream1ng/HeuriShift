"""Execute the frozen Phase 10 protocol once; --analyze only reads saved timings."""
import csv
import json
from random import Random
import sys
from time import perf_counter_ns

import h5py
import numpy as np

from bench9 import METHODS, REPS, run, board, DATA, Reference, check, panel, validate, write_table
from cohort10 import OUT, existing, id_of
from six import get_board


def preflight():
    records = json.loads((OUT/"components.json").read_text())
    seen = existing()
    rng = Random(1010001)
    check(len(records)==1000 and METHODS==("python","heap","bucket") and REPS==9,"plan")
    with h5py.File(OUT/"states.h5","r") as f:
        check(len(f)==1000,"dataset")
        for r in records:
            cid = id_of(r)
            check(cid not in seen,"overlap")
            seen[cid] = r["seed"]
            data = f[str(r["seed"])][:]
            k,d = data["key"],data["distance"]
            check(len(k)==r["states"] and k[0]==r["min_key"] and np.all(k[1:]>k[:-1]),"keys")
            check(d.max()==r["max_distance"] and d.min()==0,"distance")
            expected = []
            if d.max():
                for tag,i in (("max",d.argmax()),("random",rng.choice(np.flatnonzero(d)))):
                    expected.append(dict(panel=tag,key=int(k[i]),distance=int(d[i])))
            check(expected==r["starts"],"panel")
    return records


def measure():
    records = preflight()
    with h5py.File(DATA,"r") as f:
        for p in panel(f["train"])[:10]:
            b = board(f["train"],p)
            for m in METHODS:
                run(b,p["key"],m)
    rng = Random(1010002)
    with (OUT/"runs.csv").open("x",newline="") as runs, (OUT/"paths.csv").open("x",newline="") as paths:
        log,solutions = csv.writer(runs),csv.writer(paths)
        log.writerow("panel seed key distance rep method ns expanded calls".split())
        solutions.writerow("panel seed key distance path expanded calls".split())
        for record in records:
            b = get_board(record)
            ref = Reference(b)
            for p in record["starts"]:
                prefix = p["panel"],record["seed"],p["key"],p["distance"]
                expected = None
                for rep in range(REPS):
                    for method in rng.sample(METHODS,3):
                        begin = perf_counter_ns()
                        r = run(b,p["key"],method)
                        elapsed = perf_counter_ns()-begin
                        actual = r.path,r.expanded,r.calls
                        if expected is None:
                            check(validate(b,ref,p["key"],p["distance"],r.path)==0,"path")
                            expected = actual
                            solutions.writerow((*prefix,json.dumps(r.path),r.expanded,r.calls))
                        check(actual==expected,"solver mismatch")
                        log.writerow((*prefix,rep,method,elapsed,r.expanded,r.calls))
            runs.flush()
            paths.flush()


def analyze():
    groups = {}
    with (OUT/"runs.csv").open() as f:
        for r in csv.DictReader(f):
            values = groups.setdefault((r["panel"],int(r["seed"]),r["method"]),{})
            rep = int(r["rep"])
            check(rep not in values,"duplicate")
            values[rep] = int(r["ns"])
    seeds = sorted(r["seed"] for r in json.loads((OUT/"components.json").read_text()) if r["starts"])
    n = len(seeds)
    check(len(groups)==6*n and all(set(g)==set(range(9)) for g in groups.values()),"coverage")
    draws = np.random.default_rng(1010003).integers(n,size=(20000,n))
    summary = []
    for tag in ("max","random"):
        ms = {m:np.array([sum(groups[tag,s,m].values()) for s in seeds])/9e6 for m in METHODS}
        for base,candidate in (("heap","bucket"),("python","bucket"),("python","heap")):
            a,b = ms[base],ms[candidate]
            d = b-a
            lo,hi = np.quantile(d[draws].mean(axis=1),[.025,.975])
            summary.append(dict(panel=tag,base=base,candidate=candidate,n=n,
                base_ms=a.mean(),candidate_ms=b.mean(),delta_ms=d.mean(),lo=lo,hi=hi,
                speedup=a.mean()/b.mean(),median_ratio=np.median(a/b),
                wins=int(sum(d<0)),ties=int(sum(d==0)),losses=int(sum(d>0))))
    write_table(OUT/"summary.csv",summary)


if __name__=="__main__":
    if sys.argv[1:]==["--measure"]:
        measure()
    elif sys.argv[1:]==["--analyze"]:
        analyze()
    else:
        raise SystemExit("Use --measure once, then --analyze")
