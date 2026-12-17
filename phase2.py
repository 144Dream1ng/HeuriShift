"""Build the 1,000-seed 6x6 extension using the original, measured BFS stages."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from pilot import read, save
from six import ROOT, setup


def run_part(folder):
    for script, stage in (("six.py","discover"), ("six.py","reverse"),
                          ("verify_six.py","forward"), ("verify_six.py","certificate")):
        args = [sys.executable, str(ROOT/script), str(folder)]
        if script == "six.py":
            args.append("--worker")
        subprocess.run([*args, stage], check=True,
                       env={**os.environ, "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1"})
        print(folder.name, stage, round(read(folder/f"{stage}.json")["wall_s"],2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=5, choices=range(1,6))
    args = parser.parse_args()
    base = args.folder
    base.mkdir(parents=True, exist_ok=False)
    parts = [base/f"part{i}" for i in range(5)]
    hashes = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
              for name in ("verify_six.py", "phase2.py", "analyze_six.py")}
    save(base/"run_plan.json", dict(seed_start=630000, count=1000, cells=26, trucks=2,
        jobs=args.jobs, parts=[p.name for p in parts], sha256=hashes,
        split_seed=640000, sample_seed=650000, ratio=[8,1,1],
        split="Group by component. Sort by descending maximum distance with shuffled ties, "
              "shuffle each block of ten and assign 8/1/1. Remove pilot duplicates first."))
    for i, folder in enumerate(parts):
        setup(folder, 26, 2, 630000+200*i, 200)
        save(folder/"verification_plan.json", dict(sha256=hashes["verify_six.py"],
             certificate="all states and edges using Reference",
             forward="maximum distance, then minimum key per component"))
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run_part, parts))
    save(base/"elapsed.json", dict(wall_s=perf_counter()-start))


if __name__ == "__main__":
    main()
