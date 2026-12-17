"""Compare all shards with each other, the prior pilot and the calibration seeds."""
import hashlib
from pathlib import Path
import sys

from phase2 import run_part
from pilot import read, records, save
from puzzle import generate
from search import component_id, traverse
from six import ROOT, get_board, setup


def id_of(r):
    return component_id(get_board(r), [r["min_key"]])


def previous():
    # Other vehicle mixes cannot have the same component ID.
    known = {id_of(r):r["seed"] for r in records(ROOT/"results/six/c26t2", "seeds")}
    for seed in range(600000, 600010):
        b, k, _ = generate(seed, 6, [3,3]+[2]*9)
        known.setdefault(component_id(b, traverse(b, [k])[0]), seed)
    return known


def select(base, parts):
    seen = previous()
    picked, duplicates = {}, []
    for name in parts:
        for r in records(base/name, "seeds"):
            cid = id_of(r)
            seed = r["seed"]
            if cid in seen:
                duplicates.append(dict(seed=seed, first=seen[cid], states=r["discovery"]["visited"]))
            else:
                seen[cid] = seed
                picked[seed] = name
    return picked, duplicates


def extend(base):
    plan = read(base/"run_plan.json")
    names = plan["parts"].copy()
    if not all((base/n/"discover.json").exists() for n in names):
        raise ValueError("finish discovery before deduplicating")
    start = plan["seed_start"]+plan["count"]
    picked, dup = select(base, names)
    if len(picked)+len(dup) != plan["count"]:
        raise ValueError("missing seeds")
    while len(picked) < plan["count"]:
        name = f"extra{start}"
        folder = base/name
        count = plan["count"]-len(picked)
        setup(folder, 26, 2, start, count)
        save(folder/"verification_plan.json", read(base/names[0]/"verification_plan.json"))
        run_part(folder)
        names.append(name)
        start += count
        picked, dup = select(base, names)
    save(base/"selection.json", dict(parts=names, duplicates=dup, picked=picked,
         sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(len(picked), dup)


if __name__ == "__main__":
    extend(Path(sys.argv[1]))
