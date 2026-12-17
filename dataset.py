"""Package validated 6x6 components and a reproducible balanced training view."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import h5py
import numpy as np

from analyze_six import check, split_groups, write_table
from extend_phase2 import id_of, select
from pilot import read, records, save
from six import ROOT, get_board

SPLITS = ("train", "validation", "test")
CHANNELS = ("occupied", "target", "horizontal", "length3", "start")


def audit(base, plan, selection):
    selected, duplicates = select(base, selection["parts"])
    check({str(s):p for s,p in selected.items()} == selection["picked"]
          and duplicates == selection["duplicates"], "selection changed")
    check(len(selected) == plan["count"], "unexpected number of components")
    hashes = {**plan["sha256"], "extend_phase2.py":selection["sha256"]}
    reports = {}
    for name in selection["parts"]:
        folder = base/name
        config = read(folder/"plan.json")
        for fn, digest in {**config["sha256"], **hashes}.items():
            check(sha256((ROOT/fn).read_bytes()).hexdigest()==digest,fn)
        certificates = {r["seed"]:r for r in records(folder,"certificate")}
        forward = {r["seed"]:r for r in records(folder,"forward")}
        with h5py.File(folder/"states.h5") as f:
            check(set(map(int,f))==certificates.keys()==forward.keys(),"incomplete verification")
            for r in records(folder,"seeds"):
                seed, first = r["seed"], r["representative"]
                cert, fw, ds = certificates[first], forward[first], f[str(first)]
                data, meta = ds[:], json.loads(ds.attrs["metadata"])
                hist = dict(enumerate(np.bincount(data["distance"]).tolist()))
                check(len(data)==cert["states"] and id_of(r)==id_of(meta)
                      and hist=={int(d):v for d,v in cert["hist"].items()}, "histogram")
                b, path = get_board(meta), fw["path"]
                check(len(path)-1==max(hist)==fw["distance"]==fw["forward_distance"]
                      and path[0]==int(data["key"][data["distance"].argmax()])
                      and b.goal(path[-1]) and all(y in b.neighbors(x) for x,y in zip(path,path[1:])),
                      "forward path")
                check(seed not in reports,"repeated seed")
                reports[seed] = dict(seed=seed, part=name, states=len(data), max_distance=max(hist),
                    arcs=cert["arcs"], forward_expanded=fw["expanded"], hist=hist)
    check(sorted(reports)==list(range(plan["seed_start"],plan["seed_start"]+len(reports))),"seed gap")
    return reports


def make_channels(board, keys):
    """NCHW binary board features. Low bit encodes top-left cell."""
    masks = np.zeros((len(keys),5),dtype=np.uint64)
    for i,(car,w,radix) in enumerate(zip(board.cars,board.weights,board.bases)):
        pos = (keys//w)%radix
        bits = np.asarray(board.masks[i],dtype=np.uint64)[pos]
        masks[:,0] |= bits
        if i==0:
            masks[:,1] |= bits
        if car.axis=="H":
            masks[:,2] |= bits
        if car.length==3:
            masks[:,3] |= bits
        masks[:,4] |= bits & (~bits+np.uint64(1))
    planes = np.unpackbits(masks.astype("<u8",copy=False).view("u1").reshape(-1,5,8),
                           axis=2,bitorder="little",count=36)
    return planes.reshape(-1,5,6,6)


def sample(train, counts, limit, seed):
    """Sample without replacement in each distance stratum via global row ranks."""
    rng = Random(seed)
    quota = min(counts[d] for d in range(limit+1))
    check(quota>0, "missing training stratum")
    ranks = [np.array(sorted(rng.sample(range(counts[d]),quota))) for d in range(limit+1)]
    offsets = Counter()
    rows = np.empty((limit+1,quota),dtype=[("seed","<u4"),("key","<u4"),("distance","<u4")])
    for name, ds in train.items():
        data = ds[:]
        for d, order in enumerate(ranks):
            keys = data["key"][data["distance"]==d]
            start = offsets[d]
            offsets[d] += len(keys)
            lo, hi = np.searchsorted(order,[start,offsets[d]])
            rows[d,lo:hi]["seed"] = int(name)
            rows[d,lo:hi]["key"] = keys[order[lo:hi]-start]
            rows[d,lo:hi]["distance"] = d
    check(all(offsets[d]==counts[d] for d in range(limit+1)), "training counts")
    return rows.reshape(-1)


def write_sample(group, train, examples):
    group.create_dataset("index",data=examples,compression="gzip",shuffle=True,fletcher32=True)
    group.attrs["channels"] = json.dumps(CHANNELS)
    group.attrs["ordering"] = "distance, seed, key; shuffle index before training"
    boards = np.empty((len(examples),5,6,6),dtype="u1")
    order = np.argsort(examples["seed"])
    seeds, starts = np.unique(examples["seed"][order],return_index=True)
    for seed, ix in zip(seeds,np.split(order,starts[1:])):
        ds = train[str(seed)]
        meta = json.loads(ds.attrs["metadata"])
        boards[ix] = make_channels(get_board(meta),examples["key"][ix])
    group.create_dataset("boards",data=boards,chunks=(512,5,6,6),compression="gzip",fletcher32=True)


def package(base, dest):
    plan, selection = read(base/"run_plan.json"), read(base/"selection.json")
    reports = audit(base,plan,selection)
    maxima = {int(s):reports[int(s)]["max_distance"] for s in selection["picked"]}
    split = split_groups(maxima,Random(plan["split_seed"]),True)
    membership = {s:part for part,group in zip(SPLITS,split) for s in group}
    check(set(membership)==set(maxima) and list(map(len,split))==[800,100,100],"split")
    dest.mkdir(parents=True,exist_ok=False)
    state_counts, component_counts = {}, {}
    manifest, summary = [], {}
    for label, seeds in [("initial_1000", range(plan["seed_start"],plan["seed_start"]+plan["count"])),
                         ("selected", sorted(maxima)), *zip(SPLITS,split)]:
        hist, comps = Counter(),Counter()
        for s in seeds:
            hist.update(reports[s]["hist"])
            comps.update(reports[s]["hist"].keys())
        state_counts[label],component_counts[label] = hist,comps
        summary[label] = dict(seeds=len(seeds),states=sum(hist.values()),max_distance=max(hist),
                              arcs=sum(reports[s]["arcs"] for s in seeds),
                              states_ge12=sum(v for d,v in hist.items() if d>=12),
                              states_ge20=sum(v for d,v in hist.items() if d>=20))
    for seed,r in sorted(reports.items()):
        manifest.append({**{k:v for k,v in r.items() if k!="hist"},
                         "split":membership.get(seed,"excluded")})
    write_table(dest/"manifest.csv",manifest)
    depth_table = []
    for d in range(max(h for counts in state_counts.values() for h in counts)+1):
        item = {"distance":d}
        for label,c in state_counts.items():
            item[label+"_states"] = c[d]
            item[label+"_sources"] = component_counts[label][d]
        depth_table.append(item)
    write_table(dest/"distances.csv",depth_table)
    out = dest/"rush6.h5"
    with ExitStack() as stack:
        files = {n:stack.enter_context(h5py.File(base/n/"states.h5")) for n in selection["parts"]}
        f = stack.enter_context(h5py.File(out,"x"))
        f.attrs["plan"] = json.dumps(plan)
        for label in SPLITS:
            g = f.create_group(label)
            for s in sorted(k for k,v in membership.items() if v==label):
                source = files[reports[s]["part"]][str(s)]
                ds = g.create_dataset(str(s),data=source[:],compression="gzip",shuffle=True,fletcher32=True)
                ds.attrs["metadata"] = source.attrs["metadata"]
        examples = sample(f["train"], state_counts["train"], 12, plan["sample_seed"])
        write_sample(f.create_group("balanced_0_12"),f["train"],examples)
    summary.update(sample_size=len(examples), per_distance=len(examples)//13,
                   bytes=out.stat().st_size, sha256=sha256(out.read_bytes()).hexdigest(),
                   script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    save(dest/"summary.json",summary)
    print(summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base",type=Path)
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    package(args.base,args.dest)
