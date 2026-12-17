"""Exhaustively check the validation components without accessing the test group."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import h5py

from analyze_six import check, write_table
from heuristics import Heuristics, NAMES
from pilot import save
from search import Reference
from six import ROOT, get_board

DATA = ROOT/"results/dataset_v1/rush6.h5"


def digest(filename):
    return sha256((ROOT/filename).read_bytes()).hexdigest()


def audit(folder):
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/"plan.json",dict(split="validation", dataset_sha256=sha256(DATA.read_bytes()).hexdigest(),
        sha256={fn:digest(fn) for fn in ("puzzle.py","heuristics.py","search.py","audit_h.py")}))
    stats = [Counter() for _ in NAMES]
    examples = {}
    components = []
    with h5py.File(DATA) as f:
        for name,ds in f["validation"].items():
            b = get_board(json.loads(ds.attrs["metadata"]))
            h = Heuristics(b)
            funcs = [getattr(h,n) for n in NAMES]
            rows = ds[:]
            distances = dict(zip(rows["key"].tolist(),rows["distance"].tolist()))
            scores = {}
            local = [Counter() for _ in NAMES]
            for k,d in distances.items():
                values = tuple(fn(k) for fn in funcs)
                scores[k] = values
                check(min(values)>=0 and (d!=0 or max(values)==0),"invalid heuristic")
                for i,v in enumerate(values):
                    c = local[i]
                    c["states"] += 1
                    c["absolute"] += abs(v-d)
                    if v>d:
                        c["over"] += 1
                        c["excess"] += v-d
                        label = NAMES[i]+"_over"
                        if label not in examples or d<examples[label]["distance"]:
                            path,_ = Reference(b).solve(b.decode(k))
                            check(len(path)==d+1,"reference mismatch")
                            examples[label] = dict(seed=int(name),key=k,distance=d,h=v,
                                board=b.render(k),path=[b.encode(s) for s in path])
            arcs = 0
            for k,values in scores.items():
                for j in b.neighbors(k):
                    arcs += 1
                    if j<k:
                        continue
                    other = scores[j]
                    for i,(v,w) in enumerate(zip(values,other)):
                        if abs(v-w)>1:
                            local[i]["inconsistent"] += 1
                            label = NAMES[i]+"_edge"
                            if label not in examples:
                                a,z = (k,j) if v>w else (j,k)
                                examples[label] = dict(seed=int(name),key=a,next_key=z,
                                    h=max(v,w),next_h=min(v,w),board=b.render(a),next_board=b.render(z))
            for i,c in enumerate(local):
                c["arcs"] = arcs
                stats[i].update(c)
                components.append(dict(seed=name,h=NAMES[i],states=c["states"],absolute=c["absolute"],
                    over=c["over"],excess=c["excess"],arcs=arcs,inconsistent=c["inconsistent"]))
    write_table(folder/"audit_components.csv",components)
    save(folder/"counterexamples.json",examples)
    table = [dict(h=n,states=c["states"],mae=c["absolute"]/c["states"],over=c["over"],
             over_rate=c["over"]/c["states"],mean_excess=c["excess"]/c["over"] if c["over"] else None,
             directed_edges=c["arcs"],inconsistent=c["inconsistent"]) for n,c in zip(NAMES,stats)]
    write_table(folder/"audit.csv",table)
    print(table)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
