"""Secondary paired A* check to isolate the effect of keeping fractional predictions."""
from pathlib import Path
from random import Random
from statistics import mean
import json
import sys

import h5py

from analyze_six import check,write_table
from audit_h import DATA
from heuristics import Heuristics
from neural_search import BASE,Neural,rows,session_for
from search import Reference
from six import get_board
from solvers import solve


class Continuous(Neural):
    def __call__(self,k):
        if self.board.goal(k):
            return 0.
        self.encode(k)
        return max(0.,float(self.session.run(None,self.feed)[0][0]))


def compare(folder):
    session = session_for(folder)
    rng = Random(670002)
    trials,summary = [],[]
    refrows = {(r["panel"],r["seed"],r["h"]):r for r in
               rows(BASE/"runs.csv")+rows(folder/"runs.csv") if r["algorithm"]=="A*"}
    with h5py.File(DATA) as f:
        for item in rows(BASE/"panel.csv"):
            ds = f["validation"][item["seed"]]
            b = get_board(json.loads(ds.attrs["metadata"]))
            key,dist = int(item["key"]),int(item["distance"])
            hand = Heuristics(b)
            ref = Reference(b)
            funcs = {"H2":hand.H2, "H4":hand.H4, "ResNet":Neural(b,session),
                     "continuous":Continuous(b,session)}
            for fn in funcs.values():
                fn(key)
            for h in rng.sample(list(funcs),len(funcs)):
                result = solve(b,key,funcs[h],"A*")
                path = result.path
                check(path[0]==key and b.goal(path[-1]) and len(path)-1>=dist,"invalid solution")
                check(all(b.decode(y) in ref.neighbors(b.decode(x))
                          for x,y in zip(path,path[1:])),"step")
                if h!="continuous":
                    base = refrows[item["panel"],item["seed"],h]
                    check(result.expanded==int(base["expanded"])
                          and list(path)==json.loads(base["path"]),"replay divergence")
                trials.append(dict(**item,h=h,optimal=int(len(path)-1==dist),expanded=result.expanded,
                    total_ns=result.total_ns,length=len(path)-1,path=json.dumps(path)))
    for tag in ("max","random"):
        for h in funcs:
            r = [v for v in trials if v["panel"]==tag and v["h"]==h]
            summary.append(dict(panel=tag,h=h,n=len(r),optimal=sum(v["optimal"] for v in r),
                expanded_mean=mean(v["expanded"] for v in r),mean_ms=mean(v["total_ns"] for v in r)/1e6))
    write_table(folder/"astar_replay.csv",trials)
    write_table(folder/"astar_summary.csv",summary)
    print(summary)


if __name__=="__main__":
    compare(Path(sys.argv[1]))
