"""Read back every packaged row, split and sampled tensor against independent sources."""
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys

import h5py
import numpy as np

from analyze_six import check
from dataset import SPLITS
from extend_phase2 import previous, id_of
from pilot import read, save
from six import get_board


def grid_channels(board, keys):
    # Position tuples and individual cells, without bit masks or unpackbits.
    expected = np.zeros((len(keys),5,6,6),dtype="u1")
    positions = np.array([board.decode(int(k)) for k in keys])
    rows = np.arange(len(keys))
    for i, car in enumerate(board.cars):
        for step in range(car.length):
            p = positions[:,i]+step
            y,x = (car.lane,p) if car.axis=="H" else (p,car.lane)
            expected[rows,:,y,x] = (1,i==0,car.axis=="H",car.length==3,step==0)
    return expected


def verify(base,dest):
    summary = read(dest/"summary.json")
    selection = read(base/"selection.json")
    check(sha256((dest/"rush6.h5").read_bytes()).hexdigest()==summary["sha256"],"file digest")
    seen, sources, totals = previous(), {}, Counter()
    concentration = {}
    with ExitStack() as stack:
        f = stack.enter_context(h5py.File(dest/"rush6.h5"))
        raw = {p:stack.enter_context(h5py.File(base/p/"states.h5")) for p in selection["parts"]}
        for split, size in zip(SPLITS,(800,100,100)):
            check(len(f[split])==size,split)
            at12 = Counter()
            for name,ds in f[split].items():
                source = raw[selection["picked"][name]][name]
                data = ds[:]
                np.testing.assert_array_equal(data,source[:])
                check(ds.attrs["metadata"]==source.attrs["metadata"],"metadata")
                check(np.all(data["key"][1:]>data["key"][:-1]),"unsorted/duplicate key")
                meta = json.loads(ds.attrs["metadata"])
                cid = id_of(meta)
                check(cid not in seen and name not in sources,"overlap")
                check(int(data["key"][0])==meta["min_key"] and int(name)==meta["seed"],"identity")
                seen[cid], sources[name] = name, split
                totals[split] += len(data)
                at12[name] = int(np.count_nonzero(data["distance"]==12))
            check(totals[split]==summary[split]["states"],"size")
            concentration[split] = dict(largest=at12.most_common(1)[0],total=sum(at12.values()))
        check(sources.keys()==selection["picked"].keys(),"coverage")
        group = f["balanced_0_12"]
        ex, boards = group["index"][:], group["boards"][:]
        check(len(ex)==summary["sample_size"] and boards.shape==(len(ex),5,6,6),"shape")
        check(len(np.unique(ex[["seed","key"]]))==len(ex),"repeated example")
        np.testing.assert_array_equal(np.bincount(ex["distance"]),[summary["per_distance"]]*13)
        order = np.argsort(ex["seed"])
        seeds, starts = np.unique(ex["seed"][order],return_index=True)
        for seed, ix in zip(seeds,np.split(order,starts[1:])):
            name = str(seed)
            check(sources[name]=="train","leakage")
            ds = f["train"][name]
            data = ds[:]
            keys = ex["key"][ix]
            rows = data[np.searchsorted(data["key"],keys)]
            np.testing.assert_array_equal(rows["key"],keys)
            np.testing.assert_array_equal(rows["distance"],ex["distance"][ix])
            b = get_board(json.loads(ds.attrs["metadata"]))
            np.testing.assert_array_equal(boards[ix],grid_channels(b,keys))
    report = dict(states_checked=sum(totals.values()),components=len(sources),sample_rows=len(ex),
                  sampled_components=len(seeds),overlaps=0, distance12=concentration)
    save(dest/"verified.json",report)
    print(report)


if __name__=="__main__":
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
