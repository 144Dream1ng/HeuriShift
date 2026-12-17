"""Paired validation baseline. Persist the panel before running any solver."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean, median
import sys

import h5py
import numpy as np

from analyze_six import check, write_table
from audit_h import DATA, digest
from heuristics import Heuristics, NAMES
from pilot import read, save
from search import Reference
from six import get_board
from solvers import solve

ALGOS = ("GBFS","A*","IDA*")


def panel(validation):
    rng = Random(660000)
    items = []
    for name,ds in validation.items():
        data = ds[:]
        choices = np.flatnonzero(data["distance"])
        if len(choices)==0:
            continue
        for tag,index in (("max",int(data["distance"].argmax())),
                          ("random",int(rng.choice(choices)))):
            k,d = map(int,data[index])
            items.append(dict(panel=tag,seed=int(name),key=k,distance=d))
    return items


def summarize(folder):
    groups = defaultdict(list)
    with (folder/"runs.csv").open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            groups[r["panel"],r["algorithm"],r["h"]].append(r)
    rows = []
    for tag in ("max","random"):
        for a in ALGOS:
            for n in NAMES:
                group = groups[tag,a,n]
                expanded = [int(r["expanded"]) for r in group]
                optimal = sum(int(r["optimal"]) for r in group)
                calls = sum(int(r["calls"]) for r in group)
                rows.append(dict(panel=tag,algorithm=a,h=n,puzzles=len(group),optimal=optimal,
                    optimal_rate=optimal/len(group),expanded_sum=sum(expanded),
                    expanded_mean=mean(expanded),expanded_median=median(expanded),
                    mean_ms=mean(int(r["total_ns"]) for r in group)/1e6,
                    us_per_eval=sum(int(r["eval_ns"]) for r in group)/calls/1000,
                    extra_moves=sum(int(r["length"])-int(r["distance"]) for r in group)))
    write_table(folder/"summary.csv",rows)


def benchmark(folder):
    plan = read(folder/"plan.json")
    for name,expected in plan["sha256"].items():
        check(digest(name)==expected,name)
    folder = folder/"benchmark"
    folder.mkdir(exist_ok=False)
    save(folder/"protocol.json",dict(panel_seed=660000,order_seed=660001,algorithms=ALGOS,
        heuristics=NAMES,priority_tie="FIFO",duplicate="reopen iff strictly smaller g",
        ida="best g within iteration, fixed move order, smallest exceeded f",
        sha256={n:digest(n) for n in ("solvers.py","bench.py")}))
    order = Random(660001)
    with h5py.File(DATA) as f:
        validation = f["validation"]
        items = panel(validation)
        write_table(folder/"panel.csv",items)
        with (folder/"runs.csv").open("x",encoding="utf-8-sig",newline="") as out:
            writer = None
            for i,item in enumerate(items):
                ds = validation[str(item["seed"])]
                board = get_board(json.loads(ds.attrs["metadata"]))
                h = Heuristics(board)
                ref = Reference(board)
                start,d = item["key"],item["distance"]
                gold,stats = ref.solve(board.decode(start))
                check(len(gold)==d+1,"reference")
                tasks = [(a,n) for a in ALGOS for n in NAMES]
                order.shuffle(tasks)
                for a,n in tasks:
                    res = solve(board,start,getattr(h,n),a)
                    path = res.path
                    check(path and path[0]==start and board.goal(path[-1])
                          and len(path)>=d+1,"invalid solution")
                    check(all(board.decode(y) in ref.neighbors(board.decode(x))
                              for x,y in zip(path,path[1:])),"invalid step")
                    if n=="H0" and a in ("GBFS","A*"):
                        check(res.expanded==stats.expanded,"BFS parity")
                    if n=="H0" or (n=="H2" and a!="GBFS"):
                        check(len(path)==d+1,"optimality")
                    row = dict(**item,algorithm=a,h=n,length=len(path)-1,optimal=int(len(path)==d+1),
                             expanded=res.expanded,calls=res.calls,eval_ns=res.eval_ns,
                             total_ns=res.total_ns,iterations=res.iterations,path=json.dumps(path))
                    if writer is None:
                        writer = csv.DictWriter(out,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                out.flush()
                if (i+1)%20==0:
                    print(i+1,len(items),flush=True)
    summarize(folder)


if __name__=="__main__":
    benchmark(Path(sys.argv[1]))
