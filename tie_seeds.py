"""Recheck A* aggregates, then repeat the designed/direct tie experiment across seeds."""
from collections import defaultdict
import json
from statistics import mean
import h5py
from compare_ties import (P, BASE, DATA, Heuristics, Reference, check, digest, get_board,
                          priority, read, rows, solve, validate, write_table, compile_formula, features)
from phase5_summary import summarize


def main():
    check(digest(DATA)==read(P/"plan.json")["inputs"]["data"], "dataset")
    selected, summary = rows(P/"selected.csv"), rows(P/"astar_summary.csv")
    raw = defaultdict(list)
    def key(r):
        return tuple(r[k] for k in ("view","target","fit_seed","complexity","panel"))
    for row in rows(P/"astar_runs.csv"):
        raw[key(row)].append(row)
    for r in summary:
        group = raw[key(r)]
        check(len(group)==int(r["puzzles"])==88, "count")
        for field in ("optimal","extra","expanded"):
            check(sum(int(x[field]) for x in group)==int(r[field]), field)
        check(abs(mean(int(x["total_ns"]) for x in group)/1e6-float(r["mean_ms"]))<1e-9,"time")
    write_table(P/"conditions.csv",summarize(selected,summary))
    models = {r["fit_seed"]:compile_formula(r["equation"],7) for r in selected
              if r["view"]=="designed" and r["target"]=="direct"}
    check(len(models)==5,"seeds")
    out = []
    with h5py.File(DATA,"r") as f:
        for p in rows(BASE/"panel.csv"):
            b = get_board(json.loads(f["validation"][p["seed"]].attrs["metadata"]))
            ref, h = Reference(b), Heuristics(b)
            k,d = int(p["key"]),int(p["distance"])
            for seed, formula in models.items():
                def score(j):
                    return 0 if b.goal(j) else priority(h.H2(j),float(formula(features(b,j)[72:])))
                result = solve(b,k,score,"A*")
                check(validate(b,ref,k,d,result.path)==0,"optimal")
                out.append(dict(**p,fit_seed=seed,expanded=result.expanded,ms=result.total_ns/1e6,
                                path=json.dumps(result.path)))
    write_table(P/"tie_seeds.csv",out)
    for tag in ("max","random"):
        for seed in models:
            batch = [r for r in out if r["fit_seed"]==seed and r["panel"]==tag]
            print(tag,seed,mean(r["expanded"] for r in batch),mean(r["ms"] for r in batch))


if __name__=="__main__":
    main()
