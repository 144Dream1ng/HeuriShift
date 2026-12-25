"""Paired validation summaries from the saved Phase 8 timings."""
import csv
from collections import defaultdict

import numpy as np

from bench8 import METHODS, OUT, check, write_table


def comparisons(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = r["panel"], int(r["seed"]), r["method"]
        rep = int(r["rep"])
        check(rep not in groups[key], "duplicate measurement")
        groups[key][rep] = int(r["ns"])
    check(len(groups)==2*88*len(METHODS) and
          all(set(g)==set(range(5)) for g in groups.values()), "unbalanced")
    draws = np.random.default_rng(810001).integers(88,size=(20000,88))
    for tag in ("max","random"):
        seeds = sorted({s for p,s,m in groups if p==tag})
        check(len(seeds)==88,"panel size")
        def cost(m):
            return np.array([sum(groups[tag,s,m].values())/5e6 for s in seeds])
        for new,old in (("inc_h2","base_h2"),("inc_gp","base_gp"),
                        ("inc_gp","inc_gp_full"),("inc_gp","inc_h2")):
            a,b = cost(new),cost(old)
            lo,hi = np.quantile((a-b)[draws].mean(axis=1),[.025,.975])
            yield dict(panel=tag,new=new,old=old,mean_delta_ms=(a-b).mean(),
                       low_ms=lo,high_ms=hi,faster=int(sum(a<b)),
                       reduction_pct=100*(1-a.mean()/b.mean()),
                       median_board_reduction_pct=100*np.median(1-a/b))


if __name__ == "__main__":
    with (OUT/"runs.csv").open(encoding="utf-8-sig") as f:
        write_table(OUT/"paired.csv",list(comparisons(csv.DictReader(f))))
