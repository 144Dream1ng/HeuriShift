"""Validation metrics, including the unsolved subset and distances outside training."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import h5py
import numpy as np

from analyze_six import check,write_table
from audit_h import DATA
from dataset import make_channels
from heuristics import Heuristics
from neural_search import Neural,session_for
from pilot import save
from six import get_board


def metrics(diff):
    return Counter(n=len(diff),abs=float(np.abs(diff).sum()),sq=float((diff**2).sum()),
                   over=int((diff>0).sum()),excess=float(diff[diff>0].sum()))


def summarize(c):
    return dict(states=c["n"],mae=c["abs"]/c["n"],rmse=(c["sq"]/c["n"])**.5,
        over=c["over"],over_rate=c["over"]/c["n"],
        mean_excess=c["excess"]/c["over"] if c["over"] else None)


def evaluate(folder):
    session = session_for(folder,3)
    totals = defaultdict(Counter)
    global_rows, local_rows = [], []
    edges = violations = 0
    witnesses = {}
    with h5py.File(DATA) as f:
        for name,ds in f["validation"].items():
            b = get_board(json.loads(ds.attrs["metadata"]))
            online = Neural(b,session)
            data = ds[:]
            keys = data["key"]
            d = data["distance"].astype(float)
            raw = np.concatenate([session.run(None,{"board":make_channels(b,keys[i:i+1024]).astype("f")})[0]
                                  for i in range(0,len(keys),1024)]).astype(float)
            check(np.isfinite(raw).all(),"nonfinite output")
            continuous = np.where(d==0,0,np.maximum(raw,0))
            integer = np.floor(continuous+.5).astype(int)
            # Borderline batch outputs can differ from one-board inference by a few ulps.
            for ix in np.flatnonzero(np.abs((continuous%1)-.5)<1e-4):
                integer[ix] = online(int(keys[ix]))
            funcs = Heuristics(b)
            predictions = dict(raw=raw,goal_clamped=continuous,ResNet=integer,
                H2=np.array(list(map(funcs.H2,keys.tolist()))),
                H4=np.array(list(map(funcs.H4,keys.tolist()))))
            subsets = {"all":np.ones(len(d),bool),"unsolved":d>0,"goal":d==0,
                       "1-12":(d>0)&(d<=12),"13+":d>12}
            for distance in range(int(max(d))+1):
                subsets[f"d{distance:02}"] = d==distance
            for label,pred in predictions.items():
                err = pred-d
                for scope,mask in subsets.items():
                    if not mask.any():
                        continue
                    c = metrics(err[mask])
                    totals[scope,label].update(c)
                    if not scope.startswith("d"):
                        local_rows.append(dict(seed=name,scope=scope,h=label,**summarize(c)))
            values = dict(zip(keys.tolist(),integer.tolist()))
            targets = dict(zip(keys.tolist(),d.astype(int).tolist()))
            for k,h in values.items():
                if h>targets[k] and "over" not in witnesses:
                    witnesses["over"] = dict(seed=name,key=k,h=h,d=targets[k],board=b.render(k))
                for j in b.neighbors(k):
                    edges += 1
                    if h>1+values[j]:
                        violations += 1
                        if "edge" not in witnesses:
                            witnesses["edge"] = dict(seed=name,key=k,h=h,next_key=j,next_h=values[j],
                                                      board=b.render(k),after=b.render(j))
    for (scope,label),c in sorted(totals.items()):
        global_rows.append(dict(scope=scope,h=label,**summarize(c)))
    write_table(folder/"accuracy.csv",global_rows)
    write_table(folder/"accuracy_components.csv",local_rows)
    save(folder/"consistency.json",dict(edges=edges,violations=violations,witnesses=witnesses))
    print([r for r in global_rows if r["scope"]=="all"],edges,violations)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
