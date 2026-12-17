"""6x6 exploration. No changes to the original 5x5 implementation."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import h5py
import numpy as np
import psutil

from pilot import read, save
from puzzle import Board, Vehicle, generate
from search import component_id, traverse

ROOT = Path(__file__).resolve().parent
CONDITIONS = [(cells, trucks) for cells in (20, 24, 26) for trucks in (2, 4)]


def setup(folder, cells, trucks, start, count):
    folder.mkdir(parents=True, exist_ok=False)
    cars = (cells-3*trucks)//2
    m = 5**cars * 4**trucks
    if cars < 1 or cars*2+trucks*3 != cells or m >= 2**32:
        raise ValueError("invalid vehicle mix or key width")
    # Scale estimates from the upper end of the calibration run, not from all M indices.
    v = min(100000, m)
    save(folder/"plan.json", dict(n=6, cells=cells, trucks=trucks, cars=cars,
         lengths=[3]*trucks+[2]*(cars-1), M=m, seed_start=start, count=count,
         assumed_V_and_Q=v, estimated_bytes=dict(discover=101*v, reverse=137*v,
             forward=(64+40+8*(cars+trucks)+9)*v),
         python=sys.version, platform=platform.platform(), h5py=h5py.__version__,
         numpy=np.__version__, psutil=psutil.__version__,
         sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
                 for f in ("puzzle.py", "search.py", "pilot.py", "six.py")}))


def get_board(meta):
    return Board(6, [Vehicle(**c) for c in meta["cars"]])


def discover(folder, plan):
    seen = {}
    with h5py.File(folder/"keys.h5", "x") as out, (folder/"seeds.jsonl").open("x") as log:
        for seed in range(plan["seed_start"], plan["seed_start"]+plan["count"]):
            start = perf_counter()
            b, k, attempts = generate(seed, n=6, lengths=plan["lengths"])
            gen_s = perf_counter()-start
            start = perf_counter()
            keys, stats = traverse(b, [k])
            duration = perf_counter()-start
            first = seen.setdefault(component_id(b, keys), seed)
            meta = dict(seed=seed, representative=first, attempts=attempts,
                        initial=b.render(k), start_key=k, min_key=min(keys),
                        cars=[asdict(c) for c in b.cars], generation_s=gen_s,
                        discovery_s=duration, discovery=asdict(stats))
            if first == seed:
                ds = out.create_dataset(str(seed), data=np.array(sorted(keys), dtype="<u4"),
                                        compression="gzip", shuffle=True, fletcher32=True)
                ds.attrs["metadata"] = json.dumps(meta)
            log.write(json.dumps(meta)+"\n")
            del keys


def reverse(folder, plan):
    with h5py.File(folder/"keys.h5") as source, h5py.File(folder/"states.h5", "x") as out:
        out.attrs["plan"] = json.dumps(plan)
        for name, ds in source.items():
            meta = json.loads(ds.attrs["metadata"])
            b = get_board(meta)
            keys = ds[:].tolist()
            start = perf_counter()
            goals = [k for k in keys if b.goal(k)]
            d, stats = traverse(b, goals, keys)
            meta.update(reverse_s=perf_counter()-start, goals=len(goals), reverse=asdict(stats))
            rows = np.empty(len(keys), dtype=[("key","<u4"), ("distance","<u4")])
            rows["key"] = keys
            rows["distance"] = [d[k] for k in keys]
            saved = out.create_dataset(name, data=rows, compression="gzip", shuffle=True,
                                       fletcher32=True)
            saved.attrs["metadata"] = json.dumps(meta)
            del d, keys, goals, rows


def measure(folder, stage, action):
    plan = read(folder/"plan.json")
    proc = psutil.Process()
    before = proc.memory_info()
    start = perf_counter()
    action(folder, plan)
    duration = perf_counter()-start
    peak = proc.memory_info().peak_wset
    save(folder/f"{stage}.json", dict(wall_s=duration, rss_start=before.rss,
         peak_before=before.peak_wset, peak_rss=peak, peak_minus_start=peak-before.rss))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--start", type=int, default=610000)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--worker", choices=["discover", "reverse"])
    args = parser.parse_args()
    if args.worker:
        measure(args.folder, args.worker, dict(discover=discover, reverse=reverse)[args.worker])
        return
    if args.count <= 0:
        parser.error("count must be positive")
    args.folder.mkdir(parents=True, exist_ok=False)
    for cells, trucks in CONDITIONS:
        folder = args.folder/f"c{cells}t{trucks}"
        setup(folder, cells, trucks, args.start, args.count)
        for stage in ("discover", "reverse"):
            subprocess.run([sys.executable, __file__, str(folder), "--worker", stage], check=True)
            print(folder, stage, read(folder/f"{stage}.json"), flush=True)


if __name__ == "__main__":
    main()
