"""Replay Phase 7 statistics only, without invoking the timed experiment."""
import csv
import json
from random import Random
from statistics import mean, median

import numpy as np
from check_boot7 import verify
from phase7 import OUT, bench, check


def interval(d):
    x = np.asarray(d, dtype=float)
    n = len(x)
    if n < 2 or np.ptp(x) == 0:
        return 0, None, None
    samples = x[np.random.default_rng(740000).integers(n, size=(10000,n))]
    samples = samples[np.ptp(samples, axis=1)>0]
    count = len(samples)
    if count < 9900:
        return count, None, None
    se = x.std(ddof=1)/np.sqrt(n)
    t = (samples.mean(1)-x.mean())/(samples.std(1, ddof=1)/np.sqrt(n))
    lo, hi = x.mean()-np.quantile(t,[.975,.025])*se
    return count, float(lo), float(hi)


def analyze(folder):
    meta = json.loads((folder/"manifest.json").read_text())
    with (folder/"runs.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    check(len(rows)==70*meta["n"]==35*len(meta["starts"]), "count")
    rng = Random(720000)
    groups = {}
    it = iter(rows)
    for p in meta["starts"]:
        for rep in range(5):
            for m in rng.sample(bench.METHODS,7):
                r = next(it)
                check(all(str(v)==r[k] for k,v in p.items()) and
                      (m,rep)==(r["method"],int(r["rep"])), "schedule")
                path = json.loads(r["path"])
                check(len(path)==p["distance"]+1 and path[0]==p["key"], "path")
                ms = float(r["total_ms"])
                check(ms>0 and abs(ms-float(r["setup_ms"])-float(r["search_ms"]))<1e-8,"time")
                groups.setdefault((p["panel"],p["seed"],m),[]).append((ms,int(r["expanded"]),r["path"]))
    for group in groups.values():
        check(len(group)==5 and len({a[1:] for a in group})==1,"repeat")
    result, pairs = [], []
    for tag in ("max","random"):
        seeds = sorted(p["seed"] for p in meta["starts"] if p["panel"]==tag)
        check(len(set(seeds))==meta["n"],"seeds")
        for m in bench.METHODS:
            times, delta, counts, diff = [], [], [], []
            for s in seeds:
                a,b = groups[tag,s,m],groups[tag,s,"fast_h2"]
                times.append(mean(v[0] for v in a))
                delta.append(times[-1]-mean(v[0] for v in b))
                counts.append(a[0][1])
                diff.append(counts[-1]-b[0][1])
                pairs.append(dict(panel=tag,seed=s,method=m,ms=times[-1],
                                  delta_ms=delta[-1],expanded=counts[-1],delta_expanded=diff[-1]))
            result.append(dict(panel=tag, method=m, avg=mean(times), median=median(times),
                delta=mean(delta), median_delta=median(delta), faster=sum(x<0 for x in delta),
                tied=delta.count(0), slower=sum(x>0 for x in delta), expanded=mean(counts),
                fewer=sum(x<0 for x in diff), same=diff.count(0), more=sum(x>0 for x in diff)))
            if tag=="max" and m=="fast_gp":
                valid,lo,hi = interval(delta)
                other = verify(delta)
                check(valid==other[0] and ((lo,hi)==other[1:] or
                      np.allclose([lo,hi],other[1:],rtol=1e-10,atol=1e-12)), "independent check")
                primary = dict(n=len(delta), delta=mean(delta), valid=valid, excluded=10000-valid,
                               lo=lo,hi=hi, independent=other)
    bench.write_table(folder/"paired.csv",pairs)
    bench.write_table(folder/"analysis.csv",result)
    (folder/"primary.json").write_text(json.dumps(primary,indent=2),encoding="utf8")
    return primary


if __name__ == "__main__":
    print(analyze(OUT))
