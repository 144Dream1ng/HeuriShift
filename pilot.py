"""Reproducible Windows pilot. Each stage runs in a fresh interpreter."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import psutil

from puzzle import Board, Vehicle, generate
from search import Reference, component_id, descending_path, traverse

ROOT = Path(__file__).resolve().parent
STAGES = ("discover", "reverse", "check")


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def setup(folder, start, count, extra):
    folder.mkdir(parents=True, exist_ok=False)
    m = 4**(4+extra) * 3**2
    plan = dict(seed_start=start, count=count, n=5, lengths=[3, 3]+[2]*(3+extra),
                occupancy=(14+2*extra)/25, M=m, platform=platform.platform(),
                python=sys.version, psutil=psutil.__version__,
                estimated_bytes_at_V_Q_equal_M={
                    "discover": m*(64+28+9),
                    "reverse": m*(64+28+9+36),
                    "check_single_search": m*(64+40+8*(6+extra)+9)},
                sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                        for p in ("puzzle.py", "search.py", "pilot.py")})
    save(folder/"plan.json", plan)


def discover(plan, folder):
    seen = {}
    for seed in range(plan["seed_start"], plan["seed_start"]+plan["count"]):
        start = perf_counter()
        b, key, attempts = generate(seed, lengths=plan["lengths"])
        gen_time = perf_counter()-start
        start = perf_counter()
        depths, stats = traverse(b, [key])
        duration = perf_counter()-start
        cid = component_id(b, depths)
        match = seen.setdefault(cid, seed)
        result = dict(seed=seed, attempts=attempts, initial=b.render(key), start_key=key,
                      cars=[asdict(c) for c in b.cars], min_key=min(depths),
                      representative=match, generation_s=gen_time, discovery_s=duration,
                      discovery=asdict(stats))
        if match == seed:
            result["keys"] = sorted(depths)
        yield result


def records(folder, stage):
    with (folder/f"{stage}.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def components(plan, folder, stage):
    for rec in records(folder, stage):
        if rec["representative"] == rec["seed"]:
            yield Board(plan["n"], [Vehicle(**c) for c in rec["cars"]]), rec


def reverse(plan, folder):
    for b, rec in components(plan, folder, "discover"):
        keys = rec["keys"]
        start = perf_counter()
        goals = [k for k in keys if b.goal(k)]
        distances, stats = traverse(b, goals, keys)
        rec.update(reverse_s=perf_counter()-start, goals=len(goals),
                   reverse=asdict(stats), distances=[distances[k] for k in keys])
        yield rec


def check(plan, folder):
    for b, rec in components(plan, folder, "reverse"):
        ref = Reference(b)
        distances = dict(zip(rec["keys"], rec["distances"], strict=True))
        rows = []
        for k, d in distances.items():
            state = b.decode(k)
            neighbors = list(b.neighbors(k))
            expected = [b.encode(s) for s in ref.neighbors(state)]
            if (neighbors != expected or len(set(neighbors)) != len(neighbors)
                    or b.encode(state) != k or b.goal(k) != ref.goal(state)):
                save(folder/"edge_error.json", dict(seed=rec["seed"], board=b.render(k),
                                                    actual=neighbors, expected=expected))
                raise ValueError("state or move mismatch")
            start = perf_counter()
            path, stats = ref.solve(state)
            elapsed = perf_counter()-start
            if len(path)-1 != d:
                save(folder/"distance_error.json", dict(seed=rec["seed"], board=b.render(k),
                    reverse_path=descending_path(b, distances, k),
                    forward_path=[b.encode(s) for s in path]))
                raise ValueError("distance mismatch")
            rows.append([k, d, len(path)-1, stats.expanded, stats.visited,
                         stats.queue_max, elapsed, len(neighbors)])
        del rec["keys"], rec["distances"]
        rec["rows"] = rows
        yield rec


def worker(stage, folder):
    plan = read(folder/"plan.json")
    process = psutil.Process()
    before = process.memory_info()
    start = perf_counter()
    output = folder/f"{stage}.jsonl"
    with output.open("x", encoding="utf8") as out:
        for rec in dict(discover=discover, reverse=reverse, check=check)[stage](plan, folder):
            out.write(json.dumps(rec)+"\n")
    after = process.memory_info()
    save(folder/f"{stage}.json", dict(wall_s=perf_counter()-start,
         rss_start=before.rss, peak_before=before.peak_wset, peak_rss=after.peak_wset,
         peak_minus_start=after.peak_wset-before.rss, output_bytes=output.stat().st_size))


def summarize(folder):
    import h5py
    import numpy as np
    plan = read(folder/"plan.json")
    dist = Counter()
    maxima = Counter()
    duplicates = {}
    times = Counter()
    queues = Counter()
    edges = expanded = max_visited = 0
    for rec in records(folder, "discover"):
        times["generate"] += rec["generation_s"]
        times["discover"] += rec["discovery_s"]
        queues["discover"] = max(queues["discover"], rec["discovery"]["queue_max"])
        if rec["representative"] != rec["seed"]:
            duplicates[rec["seed"]] = rec["representative"]
    dtype = np.dtype([(name, "<u4") for name in
        ("key", "distance", "forward_distance", "expanded", "visited", "queue_max")]
        + [("seconds", "<f8"), ("degree", "<u4")])
    out = folder/"states.h5"
    with h5py.File(out, "x") as f:
        f.attrs["plan"] = json.dumps(plan)
        f.attrs["h5py"] = h5py.__version__
        f.attrs["numpy"] = np.__version__
        for b, rec in components(plan, folder, "check"):
            rows = rec.pop("rows")
            ds = f.create_dataset(str(rec["seed"]), data=np.array(list(map(tuple, rows)),
                                  dtype=dtype), compression="gzip", shuffle=True, fletcher32=True)
            ds.attrs["metadata"] = json.dumps(rec)
            times["reverse"] += rec["reverse_s"]
            queues["reverse"] = max(queues["reverse"], rec["reverse"]["queue_max"])
            maxima[max(r[1] for r in rows)] += 1
            for k, d, fd, ex, v, q, sec, deg in rows:
                dist[d] += 1
                expanded += ex
                edges += deg
                max_visited = max(max_visited, v)
                queues["forward"] = max(queues["forward"], q)
                times["forward"] += sec
    with h5py.File(out, "r") as f:
        if len(f)+len(duplicates) != plan["count"]:
            raise ValueError("missing components")
        for b, rec in components(plan, folder, "check"):
            ds = f[str(rec["seed"])]
            expected = np.array(list(map(tuple, rec.pop("rows"))), dtype=dtype)
            np.testing.assert_array_equal(ds[:], expected)
            if json.loads(ds.attrs["metadata"]) != rec:
                raise ValueError("metadata mismatch")
    result = dict(components=sum(maxima.values()), duplicate_to_first=duplicates,
                  component_max_dist=dict(sorted(maxima.items())), states=sum(dist.values()),
                  distance_counts=dict(sorted(dist.items())), mismatches=0, directed_edges=edges,
                  forward_expanded=expanded, forward_max_visited=max_visited, queue_max=queues,
                  compute_seconds=times, hdf5_bytes=out.stat().st_size,
                  stages={stage: read(folder/f"{stage}.json") for stage in STAGES})
    save(folder/"summary.json", result)
    print(folder, result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--start", type=int, default=20261217)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--extra", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--worker", choices=STAGES, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        worker(args.worker, args.folder)
        return
    if args.count < 1:
        p.error("count must be positive")
    setup(args.folder, args.start, args.count, args.extra)
    for stage in STAGES:
        subprocess.run([sys.executable, __file__, str(args.folder), "--worker", stage], check=True)
    summarize(args.folder)


if __name__ == "__main__":
    main()
