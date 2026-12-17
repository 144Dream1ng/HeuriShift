"""Phase 3 panel with online single-board CPU inference. No distance or inference cache."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys

import h5py
import numpy as np
import onnxruntime as ort

from analyze_six import check,write_table
from audit_h import DATA,digest
from bench import ALGOS
from dataset import make_channels
from pilot import read, save
from search import Reference
from six import ROOT, get_board
from solvers import solve

BASE = ROOT/"results/phase3/benchmark"


def session_for(folder,threads=1):
    path = folder/"distance.onnx"
    check(sha256(path.read_bytes()).hexdigest()==read(folder/"export.json")["sha256"],"model digest")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path),options,providers=["CPUExecutionProvider"])


class Neural:
    def __init__(self,b,session):
        self.board = b
        self.session = session
        self.x = np.empty((1,5,6,6),np.float32)
        self.feed = {"board":self.x}
        self.placements = []
        for i,car in enumerate(b.cars):
            options = []
            for p in range(b.bases[i]):
                cells = tuple(car.cells(6,p))
                slots = [*cells,144+cells[0]]
                for channel,active in ((1,i==0),(2,car.axis=="H"),(3,car.length==3)):
                    if active:
                        slots.extend(36*channel+j for j in cells)
                options.append(slots)
            self.placements.append(options)

    def encode(self,k):
        slots = []
        for base,options in zip(self.board.bases,self.placements):
            k,p = divmod(k,base)
            slots.extend(options[p])
        self.x.fill(0)
        self.x.put(slots,1.)
        return self.x

    def __call__(self,k):
        if self.board.goal(k):
            return 0
        self.encode(k)
        value = float(self.session.run(None,self.feed)[0][0])
        return max(0,int(value+.5))


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def summarize(folder):
    raw = rows(folder/"runs.csv")
    baseline = rows(BASE/"runs.csv")
    summaries = rows(BASE/"summary.csv")
    check(len(raw)==len(rows(BASE/"panel.csv"))*len(ALGOS),"incomplete benchmark")
    paired = []
    for tag in ("max","random"):
        for algorithm in ALGOS:
            def group(items):
                return [r for r in items if r["panel"]==tag and r["algorithm"]==algorithm]
            r = group(raw)
            optimal = sum(int(v["optimal"]) for v in r)
            expanded = [int(v["expanded"]) for v in r]
            summaries.append(dict(panel=tag,algorithm=algorithm,h="ResNet",puzzles=len(r),
                optimal=optimal,optimal_rate=optimal/len(r),expanded_sum=sum(expanded),
                expanded_mean=mean(expanded),expanded_median=median(expanded),
                mean_ms=mean(int(v["total_ns"]) for v in r)/1e6,
                us_per_eval=sum(int(v["eval_ns"]) for v in r)/sum(int(v["calls"]) for v in r)/1000,
                extra_moves=sum(int(v["length"])-int(v["distance"]) for v in r)))
            for h in ("H2","H4"):
                base = {(v["seed"],v["key"]):v for v in group(baseline) if v["h"]==h}
                check(len(base)==len(r)==len({(v["seed"],v["key"]) for v in r}),"unpaired")
                diff = Counter()
                for v in r:
                    w = base[v["seed"],v["key"]]
                    change = int(v["expanded"])-int(w["expanded"])
                    diff["less" if change<0 else "more" if change>0 else "equal"] += 1
                    if v["optimal"]==w["optimal"]=="1":
                        diff["both_optimal"] += 1
                        diff["resnet_matched"] += int(v["expanded"])
                        diff["base_matched"] += int(w["expanded"])
                paired.append(dict(panel=tag,algorithm=algorithm,baseline=h,
                    **{k:diff[k] for k in ("less","equal","more","both_optimal","resnet_matched","base_matched")}))
    write_table(folder/"comparison.csv",summaries)
    write_table(folder/"paired.csv",paired)
    print(summaries[-6:])


def benchmark(folder):
    check(digest("solvers.py")==read(BASE/"protocol.json")["sha256"]["solvers.py"],"solver drift")
    check(read(folder/"plan.json")["data"]==read(BASE.parent/"plan.json")["dataset_sha256"]
          ==sha256(DATA.read_bytes()).hexdigest(),"dataset drift")
    session = session_for(folder)
    for _ in range(20):
        session.run(None,{"board":np.zeros((1,5,6,6),np.float32)})
    save(folder/"search_plan.json",dict(threads=1,cache=False,engine="ONNX Runtime CPU",
        script_sha256=digest("neural_search.py"),panel_sha256=sha256((BASE/"panel.csv").read_bytes()).hexdigest()))
    with h5py.File(DATA) as f, (folder/"runs.csv").open("x",encoding="utf-8-sig",newline="") as out:
        writer = None
        for i,item in enumerate(rows(BASE/"panel.csv")):
            ds = f["validation"][item["seed"]]
            b = get_board(json.loads(ds.attrs["metadata"]))
            key,d = int(item["key"]),int(item["distance"])
            h = Neural(b,session)
            ref = Reference(b)
            np.testing.assert_array_equal(h.encode(key),make_channels(b,np.array([key])))
            for a in ALGOS:
                result = solve(b,key,h,a)
                path = result.path
                check(path and path[0]==key and b.goal(path[-1]) and len(path)-1>=d,"path")
                check(all(b.decode(y) in ref.neighbors(b.decode(x)) for x,y in zip(path,path[1:])),"step")
                row = dict(**item,algorithm=a,h="ResNet",length=len(path)-1,
                    optimal=int(len(path)==d+1),expanded=result.expanded,calls=result.calls,
                    eval_ns=result.eval_ns,total_ns=result.total_ns,iterations=result.iterations,
                    path=json.dumps(path))
                if writer is None:
                    writer = csv.DictWriter(out,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
            if (i+1)%20==0:
                print("completed",i+1,flush=True)
    summarize(folder)


if __name__=="__main__":
    benchmark(Path(sys.argv[1]))
