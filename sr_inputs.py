"""Construct paired design matrices and verify the feature/label alignment."""
from pathlib import Path
import sys
import json
from hashlib import sha256

import h5py
import numpy as np

from analyze_six import check
from audit_h import DATA,digest
from dataset import make_channels
from neural_search import session_for
from pilot import save,read
from six import ROOT,get_board
from sr_features import features


def build(dest):
    dest.mkdir(parents=True,exist_ok=False)
    model = ROOT/"results/phase4"
    net = session_for(model,2)
    plan = dict(data=sha256(DATA.read_bytes()).hexdigest(),teacher=read(model/"export.json")["sha256"],
                features=digest("sr_features.py"),script=digest("sr_inputs.py"))
    check(plan["data"]==read(model/"plan.json")["data"],"different dataset")
    with h5py.File(DATA) as f:
        tr = f["balanced_0_12"]
        ids = tr["index"][:]
        check(set(map(str,ids["seed"])).isdisjoint(f["validation"]),"overlap")
        check(np.bincount(ids["distance"]).tolist()==[10750]*13,"source distribution")
        x = np.empty((len(ids),79),np.float32)
        boards = tr["boards"][:]
        order = np.argsort(ids["seed"])
        names,starts = np.unique(ids["seed"][order],return_index=True)
        for name,ix in zip(names,np.split(order,starts[1:])):
            ds = f["train"][str(name)]
            b = get_board(json.loads(ds.attrs["metadata"]))
            keys = ids["key"][ix]
            np.testing.assert_array_equal(make_channels(b,keys),boards[ix])
            x[ix] = np.stack([features(b,k) for k in keys.tolist()])
        teach = np.concatenate([net.run(None,{"board":boards[i:i+1024].astype("f")})[0]
                                for i in range(0,len(ids),1024)])
        check(np.isfinite(teach).all() and np.isfinite(x).all(),"nonfinite input")
        np.save(dest/"teacher.npy",teach)
        np.save(dest/"train.npy",x)
        np.save(dest/"direct.npy",ids["distance"].astype("f"))
        np.save(dest/"ids.npy",ids)
        print("paired training rows",len(ids),flush=True)
        total = sum(len(ds) for ds in f["validation"].values())
        val = np.lib.format.open_memmap(dest/"validation.npy",mode="w+",dtype="f",shape=(total,79))
        offset = 0
        labels = np.empty(total,dtype=ids.dtype)
        for name,ds in f["validation"].items():
            b = get_board(json.loads(ds.attrs["metadata"]))
            rows = ds[:]
            ix = slice(offset,offset+len(ds))
            val[ix] = np.stack([features(b,k) for k in rows["key"].tolist()])
            labels[ix]["seed"] = int(name)
            labels[ix]["key"] = rows["key"]
            labels[ix]["distance"] = rows["distance"]
            offset += len(ds)
        val.flush()
        np.save(dest/"validation_ids.npy",labels)
    plan.update(training=len(ids),validation=offset,arrays={p.name:sha256(p.read_bytes()).hexdigest()
                for p in sorted(dest.glob("*.npy"))})
    save(dest/"inputs.json",plan)
    print(plan)


if __name__=="__main__":
    build(Path(sys.argv[1]))
