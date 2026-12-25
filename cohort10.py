"""Generate the final cohort in seed order, independently of solver timings."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from random import Random

import h5py
import numpy as np

from extend_phase2 import previous, id_of
from pilot import records
from puzzle import generate
from search import traverse
from six import ROOT

OUT = ROOT/"results/phase10"


def existing():
    seen = previous()
    base = ROOT/"results/phase2"
    for part in json.loads((base/"selection.json").read_text())["parts"]:
        for r in records(base/part,"seeds"):
            seen.setdefault(id_of(r),r["seed"])
    return seen


def create(seed):
    board,k,_ = generate(seed,6,[3,3]+[2]*9)
    keys,_ = traverse(board,[k])
    distances,_ = traverse(board,[j for j in keys if board.goal(j)],keys)
    data = np.array(sorted(distances.items()),dtype=[("key","<u4"),("distance","<u4")])
    return dict(seed=seed,initial=k,cars=[asdict(c) for c in board.cars],
                min_key=int(data["key"][0]),states=len(data),
                max_distance=int(data["distance"].max())),data


def main():
    seen = existing()
    rng = Random(1010001)
    accepted,duplicates = [],[]
    seed = 1011000
    OUT.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=5) as pool, h5py.File(OUT/"states.h5","x") as f:
        while len(accepted)<1000:
            count = min(100,1000-len(accepted))
            for r,data in pool.map(create,range(seed,seed+count)):
                identity = id_of(r)
                if identity in seen:
                    duplicates.append(dict(seed=r["seed"],first=seen[identity]))
                    continue
                seen[identity] = r["seed"]
                r["starts"] = []
                if r["max_distance"]:
                    dist = data["distance"]
                    for tag,i in (("max",dist.argmax()),("random",rng.choice(np.flatnonzero(dist)))):
                        r["starts"].append(dict(panel=tag,key=int(data["key"][i]),distance=int(dist[i])))
                f.create_dataset(str(r["seed"]),data=data,compression="gzip",shuffle=True,fletcher32=True)
                accepted.append(r)
            seed += count
            print(len(accepted),len(duplicates),flush=True)
    for name,items in (("components",accepted),("duplicates",duplicates)):
        (OUT/(name+".json")).write_text(json.dumps(items,indent=1),encoding="utf8")


if __name__ == "__main__":
    main()
