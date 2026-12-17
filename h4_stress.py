"""Conditional diagnostic only. Do not merge these rows with the paired benchmark."""
import csv
import json
from pathlib import Path
import sys

import h5py

from analyze_six import check, write_table
from audit_h import DATA, digest
from heuristics import Heuristics
from pilot import read, save
from search import Reference
from six import get_board
from solvers import solve


class ReverseOrder:
    def __init__(self,board):
        self.goal = board.goal
        self.moves = board.neighbors

    def neighbors(self,key):
        return reversed(list(self.moves(key)))


def stress(folder):
    check(read(folder/"plan.json")["sha256"]["heuristics.py"]==digest("heuristics.py"),"heuristics")
    check(read(folder/"benchmark/protocol.json")["sha256"]["solvers.py"]==digest("solvers.py"),"solver")
    with (folder/"audit.csv").open(encoding="utf-8-sig") as stream:
        expected = next(int(r["over"]) for r in csv.DictReader(stream) if r["h"]=="H4")
    cases, examples = [], {}
    with h5py.File(DATA) as f:
        for name,ds in f["validation"].items():
            b = get_board(json.loads(ds.attrs["metadata"]))
            reverse = ReverseOrder(b)
            ref = Reference(b)
            fn = Heuristics(b).H4
            data = ds[:]
            dist = dict(zip(data["key"].tolist(),data["distance"].tolist()))
            for k,d in dist.items():
                value = fn(k)
                if value<=d:
                    continue
                for a in ("A*","IDA*","IDA* reversed"):
                    result = (solve(reverse,k,fn,"IDA*") if a=="IDA* reversed" else solve(b,k,fn,a))
                    path = result.path
                    check(path[0]==k and b.goal(path[-1]) and len(path)>=d+1,"solution")
                    check(all(b.decode(y) in ref.neighbors(b.decode(x))
                              for x,y in zip(path,path[1:])),"transition")
                    cases.append(dict(seed=name,key=k,distance=d,H4=value,algorithm=a,
                                      length=len(path)-1,expanded=result.expanded))
                    if len(path)>d+1 and a not in examples:
                        gold,_ = ref.solve(b.decode(k))
                        check(len(gold)==d+1,"BFS")
                        examples[a] = dict(**cases[-1],board=b.render(k),path=path,
                                           optimum=[b.encode(s) for s in gold])
    check(len(cases)==3*expected,"conditional count")
    write_table(folder/"h4_stress.csv",cases)
    save(folder/"h4_failures.json",examples)
    for a in ("A*","IDA*","IDA* reversed"):
        print(a,sum(r["length"]>r["distance"] for r in cases if r["algorithm"]==a),expected)


if __name__=="__main__":
    stress(Path(sys.argv[1]))
