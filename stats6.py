"""Component-paired exploratory analysis of frozen Phase 6-3 validation logs."""
import csv
import math
from collections import defaultdict
from statistics import NormalDist, mean

import numpy as np

from bench_fast6 import METHODS, OUT as SOURCE
from analyze_six import check, write_table

OUT = SOURCE.parent / "phase6_stats"
PANELS = ("max", "random")
BASE = "fast_h2"
CANDIDATES = ("linear", "fast_gp", "single")


def aggregate(rows):
    groups = defaultdict(dict)
    identities = {}
    for r in rows:
        panel, seed, method = r["panel"], int(r["seed"]), r["method"]
        check(panel in PANELS and method in METHODS, "unknown stratum")
        key = panel, seed
        identity = int(r["key"]), int(r["distance"])
        check(identities.setdefault(key, identity) == identity, "unpaired start")
        group = groups[panel, seed, method]
        rep = int(r["rep"])
        check(rep not in group, "duplicate repeat")
        ms = float(r["total_ms"])
        check(math.isfinite(ms) and ms > 0, "invalid time")
        group[rep] = int(r["expanded"]), ms
    seeds = sorted({s for _, s in identities})
    check(len(seeds) == 88, "component count")
    values = {}
    for panel in PANELS:
        for seed in seeds:
            for method in METHODS:
                k = panel, seed, method
                group = groups[k]
                check(set(group) == set(range(5)), "missing repeat")
                counts, times = zip(*group.values())
                check(len(set(counts)) == 1, "expansion drift")
                values[k] = counts[0], mean(times)
    return seeds, values


def sign_p(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses)+1)) / 2**n)


def holm(rows):
    bound = 0.
    for i, r in enumerate(sorted(rows, key=lambda r: r["p"])):
        bound = max(bound, min(1., (len(rows)-i)*r["p"]))
        r["holm"] = bound


def bca(d, samples):
    """Bias-corrected accelerated interval for a paired mean."""
    z = NormalDist()
    avg = d.mean()
    centered = d - avg
    ss = float(sum(centered**2))
    if not ss:
        return avg, avg
    acc = float(sum(centered**3)) / (6*ss**1.5)
    fraction = (np.mean(samples < avg) + np.mean(samples <= avg))/2
    bias = z.inv_cdf(float(fraction))
    def adjusted(p):
        t = bias + z.inv_cdf(p)
        return z.cdf(bias + t/(1-acc*t))
    return np.quantile(samples, [adjusted(.025), adjusted(.975)])


def analyze(rows):
    seeds, values = aggregate(rows)
    n = len(seeds)
    draws = np.random.default_rng(730000).integers(n, size=(20000, n))
    summary, paired = [], []
    for panel in PANELS:
        for method in CANDIDATES:
            for j, metric in enumerate(("expanded", "total_ms")):
                d = np.array([values[panel,s,method][j]-values[panel,s,BASE][j] for s in seeds])
                samples = d[draws].mean(axis=1)
                low, high = np.quantile(samples, [.025, .975])
                left, right = bca(d, samples)
                loo = (d.sum()-d)/(n-1)
                wins, losses = int(sum(d<0)), int(sum(d>0))
                summary.append(dict(panel=panel, method=method, metric=metric,
                    avg=d.mean(), lo=low, hi=high, bca_lo=left, bca_hi=right, median=np.median(d),
                    wins=wins, ties=n-wins-losses, losses=losses,
                    loo_min=loo.min(), loo_max=loo.max(), p=sign_p(wins, losses)))
                paired.extend(dict(panel=panel, method=method, metric=metric, seed=s,
                                   delta=x) for s,x in zip(seeds,d))
    holm(summary)
    return summary, paired


if __name__ == "__main__":
    with (SOURCE/"runs.csv").open(encoding="utf-8-sig") as f:
        summary, paired = analyze(csv.DictReader(f))
    OUT.mkdir(parents=True, exist_ok=True)
    write_table(OUT/"summary.csv", summary)
    write_table(OUT/"paired.csv", paired)
