"""Derive condition, distance and split summaries from the verified pilot outputs."""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random
import sys

import h5py
import numpy as np

from pilot import read, records, save
from six import CONDITIONS, ROOT, get_board


def check(value, msg):
    if not value:
        raise ValueError(msg)


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def split_groups(groups, rng, stratified):
    seeds = sorted(groups)
    n = len(seeds)//10
    order = rng.sample(seeds, len(seeds))
    if not stratified:
        return order[:8*n], order[8*n:9*n], order[9*n:]
    order.sort(key=groups.get, reverse=True)
    train, valid, test = [], [], []
    for offset in range(0, len(order), 10):
        block = rng.sample(order[offset:offset+10], 10)
        train.extend(block[:8])
        valid.append(block[8])
        test.append(block[9])
    return train, valid, test


def score_splits(groups, trials=1000, stratified=False):
    # Group by the seed shared between conditions. In this pilot no components repeat.
    seeds = sorted(groups)
    if len(seeds) % 10 or not seeds:
        raise ValueError("use a nonempty multiple of 10 unique seed groups")
    rng = Random(620000)
    hits = Counter()
    for _ in range(trials):
        splits = split_groups(groups, rng, stratified)
        lowest = min(max(groups[s] for s in split) for split in splits)
        for d in (5, 8, 10, 12, 15):
            hits[d] += int(lowest >= d)
    return dict(method="stratified" if stratified else "random", trials=trials,
                **{f"all_three_ge{d}":v for d,v in hits.items()})


def condition(folder):
    plan = read(folder/"plan.json")
    hashes = dict(plan["sha256"])
    hashes["verify_six.py"] = read(folder/"verification_plan.json")["sha256"]
    for filename, expected in hashes.items():
        check(hashlib.sha256((ROOT/filename).read_bytes()).hexdigest() == expected, filename)
    cert = {r["seed"]: r for r in records(folder,"certificate")}
    fw = {r["seed"]: r for r in records(folder,"forward")}
    info = {r["seed"]: r for r in records(folder,"seeds")}
    check(cert.keys() == fw.keys() == info.keys() and len(info) == plan["count"],
          "This analysis requires one distinct component per seed")
    total = Counter()
    by_depth = Counter()
    groups = {}
    details = []
    with h5py.File(folder/"states.h5") as f:
        for s, record in cert.items():
            ds = f[str(s)]
            data = ds[:]
            meta = json.loads(ds.attrs["metadata"])
            hist = {int(d):v for d,v in record["hist"].items()}
            actual = np.bincount(data["distance"])
            check(hist == dict(enumerate(actual.tolist())), "distance histogram")
            dmax = max(hist)
            r = fw[s]
            check(dmax == r["distance"] == r["forward_distance"], "forward mismatch")
            check(r["key"] == int(data["key"][data["distance"].argmax()]), "tie break")
            board = get_board(meta)
            path = r["path"]
            check(len(path)==dmax+1 and path[0]==r["key"] and board.goal(path[-1])
                  and all(y in board.neighbors(x) for x,y in zip(path,path[1:])), "invalid path")
            groups[s] = dmax
            total.update(hist)
            by_depth.update(hist.keys())
            details.append(dict(condition=folder.name, seed=s, states=len(ds), dmax=dmax,
                        goals=hist[0], discovery_s=meta["discovery_s"], reverse_s=meta["reverse_s"],
                        queue_discover=meta["discovery"]["queue_max"], queue_reverse=meta["reverse"]["queue_max"],
                        queue_forward=r["queue_max"], expanded_forward=r["expanded"], forward_s=r["seconds"]))
    num = sum(total.values())
    row = dict(condition=folder.name, cells=plan["cells"], cars=plan["cars"], trucks=plan["trucks"],
               M=plan["M"], components=len(groups), states=num, max_distance=max(total),
               max_states=max(d["states"] for d in details), median_states=float(np.median([d["states"] for d in details])),
               directed_edges=sum(r["arcs"] for r in cert.values()), forward_checked=len(fw),
               forward_mismatches=sum(r["distance"] != r["forward_distance"] for r in fw.values()),
               disk_bytes=(folder/"states.h5").stat().st_size)
    for d in (3,5,8,10,12,15):
        row[f"states_ge{d}"] = sum(v for k,v in total.items() if k>=d)
        row[f"components_ge{d}"] = by_depth[d]
    for stage in ("discover","reverse","forward","certificate"):
        metric = read(folder/f"{stage}.json")
        for key in ("wall_s","rss_start","peak_rss","peak_minus_start"):
            row[f"{stage}_{key}"] = metric[key]
    depths = [dict(condition=folder.name,distance=k,states=total[k],components=by_depth[k])
              for k in sorted(total)]
    return row, depths, details, groups


def analyze(base):
    rows, depths, details, trials = [], [], [], []
    combined = {}
    for cells, trucks in CONDITIONS:
        name = f"c{cells}t{trucks}"
        row, hist, components, groups = condition(base/name)
        rows.append(row)
        depths.extend(hist)
        details.extend(components)
        for mode in (False, True):
            trials.append(dict(condition=name, **score_splits(groups, stratified=mode)))
        for s, d in groups.items():
            combined[s] = max(combined.get(s,0), d)
    for mode in (False, True):
        trials.append(dict(condition="all", **score_splits(combined, stratified=mode)))
    for name, data in (("conditions", rows), ("distances", depths), ("components", details),
                       ("split_simulation", trials)):
        write_table(base/f"{name}.csv", data)
    summary = {key:sum(row[key] for row in rows) for key in
               ("states", "components","directed_edges","forward_checked","forward_mismatches",
                "disk_bytes","states_ge3","states_ge5","states_ge8","states_ge10","states_ge12","states_ge15")}
    summary.update(max_distance=max(combined.values()), seed_groups=len(combined),
                   seed_groups_by_distance={d:sum(m>=d for m in combined.values())
                                            for d in range(max(combined.values())+1)})
    save(base/"summary.json",summary)
    print(summary)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
