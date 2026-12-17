"""Validate all 6x6 labels on disk. Run one fresh forward search per component."""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import h5py
import numpy as np

from pilot import read, save
from puzzle import generate
from search import Reference, descending_path
from six import CONDITIONS, get_board, measure


def certify(ref, labels):
    # Every legal move must stay in the component and change the distance by at most one.
    # Every non-goal must also have a path descending one level per step.
    arcs = 0
    for state, d in labels.items():
        if (d == 0) != ref.goal(state):
            raise ValueError(("goal", state, d))
        descends = d == 0
        for neighbor in ref.neighbors(state):
            other = labels[neighbor]
            if abs(d-other) > 1:
                raise ValueError(("edge", state, neighbor, d, other))
            descends |= other == d-1
            arcs += 1
        if not descends:
            raise ValueError(("no descent", state, d))
    return arcs


def certificate(folder, plan):
    with h5py.File(folder/"keys.h5") as source, h5py.File(folder/"states.h5") as f, \
            (folder/"certificate.jsonl").open("x") as out:
        if set(source) != set(f) or json.loads(f.attrs["plan"]) != plan:
            raise ValueError("file metadata")
        seeds = [json.loads(line) for line in (folder/"seeds.jsonl").read_text().splitlines()]
        if [r["seed"] for r in seeds] != list(range(plan["seed_start"], plan["seed_start"]+plan["count"])):
            raise ValueError("incomplete seed list")
        for r in seeds:
            b, key, _ = generate(r["seed"], 6, plan["lengths"])
            ds = source[str(r["representative"])]
            if (b.render(key) != r["initial"] or key != r["start_key"] or not b.goal(key)
                    or b.cars != get_board(json.loads(ds.attrs["metadata"])).cars or key not in ds[:]):
                raise ValueError(("seed", r["seed"]))
        ids = set()
        for name, ds in f.items():
            meta = json.loads(ds.attrs["metadata"])
            b = get_board(meta)
            rows = ds[:]
            np.testing.assert_array_equal(rows["key"], source[name][:])
            cid = (b.cars, meta["min_key"])
            if (cid in ids or meta["min_key"] != int(rows["key"].min())
                    or len(rows) != meta["discovery"]["visited"] or b.size != plan["M"]):
                raise ValueError(("component metadata", name))
            ids.add(cid)
            labels = {b.decode(k): d for k, d in zip(rows["key"].tolist(), rows["distance"].tolist())}
            if len(labels) != len(rows):
                raise ValueError("duplicate state")
            start = perf_counter()
            arcs = certify(Reference(b), labels)
            out.write(json.dumps(dict(seed=int(name), states=len(rows), arcs=arcs,
                                 check_s=perf_counter()-start, hist=Counter(labels.values())))+"\n")
            del labels


def forward(folder, plan):
    with h5py.File(folder/"states.h5") as f, (folder/"forward.jsonl").open("x") as out:
        for name, ds in f.items():
            meta = json.loads(ds.attrs["metadata"])
            b = get_board(meta)
            rows = ds[:]
            index = int(rows["distance"].argmax())
            k, d = map(int, rows[index])
            ref = Reference(b)
            start = perf_counter()
            path, stats = ref.solve(b.decode(k))
            elapsed = perf_counter()-start
            rec = dict(seed=int(name), key=k, distance=d, forward_distance=len(path)-1,
                       seconds=elapsed, path=[b.encode(p) for p in path], **asdict(stats))
            if d != len(path)-1:
                depths = dict(zip(rows["key"].tolist(), rows["distance"].tolist()))
                save(folder/"mismatch.json", dict(**rec, board=b.render(k),
                                                  reverse_path=descending_path(b, depths, k)))
                raise ValueError(("forward", name))
            out.write(json.dumps(rec)+"\n")


if __name__ == "__main__":
    base = Path(sys.argv[1])
    if len(sys.argv) == 3:
        stage = sys.argv[2]
        measure(base, stage, dict(certificate=certificate, forward=forward)[stage])
    else:
        for cells, trucks in CONDITIONS:
            folder = base/f"c{cells}t{trucks}"
            save(folder/"verification_plan.json", dict(
                sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                certificate="all states and edges using Reference",
                forward="maximum distance, then minimum key per component"))
            for stage in ("forward", "certificate"):
                subprocess.run([sys.executable, __file__, str(folder), stage], check=True)
                print(folder, stage, read(folder/f"{stage}.json"), flush=True)
