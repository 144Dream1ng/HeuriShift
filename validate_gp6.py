"""Paired validation on frozen winners; no training or model selection."""
import ast
import csv
from random import Random
from statistics import mean

import h5py

from gp6 import OUT, DATA, Pressure, compile_tree, priority, problems
from phase6 import H2, H4, Reference, check, json, panel, scorer, solve, validate, write_table


def selected(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:
        trees = {r["tree"] for r in csv.DictReader(f) if int(r["selected"])}
    tree, = trees
    return compile_tree(ast.literal_eval(tree))


def evaluate(data):
    rng = Random(710004)
    seeded = selected("selection.csv")
    random = selected("random_selection.csv")
    runs = []
    for case, p in problems(data, panel(data)):
        board, h = case.board, case.h
        ref = Reference(board)

        def gp_score(k, fn):
            v = case.pressure(k)
            return priority(v[1], fn(v))

        methods = [("H2", scorer(h, H2)), ("H4", scorer(h, H4)),
                   ("seeded", lambda k: gp_score(k, seeded)),
                   ("random_gp", lambda k: gp_score(k, random))]
        for rep in range(3):
            rng.shuffle(methods)
            for name, fn in methods:
                r = solve(board, p["key"], fn, "A*")
                check(validate(board, ref, p["key"], p["distance"], r.path)==0, "path")
                runs.append(dict(**p, method=name, rep=rep, expanded=r.expanded,
                                 ms=r.total_ns/1e6, path=json.dumps(r.path)))
    write_table(OUT/"runs.csv", runs)
    output = []
    for tag in ("max", "random"):
        group = [r for r in runs if r["panel"] == tag]
        base = {r["seed"]:r["expanded"] for r in group if r["method"]=="H4"}
        for name in ("H2","H4","seeded","random_gp"):
            rows = [r for r in group if r["method"]==name]
            diff = [r["expanded"]-base[r["seed"]] for r in rows if not r["rep"]]
            output.append(dict(panel=tag, method=name, n=len(diff),
                               expanded=mean(r["expanded"] for r in rows),
                               ms=mean(r["ms"] for r in rows), fewer=sum(x<0 for x in diff),
                               same=diff.count(0), more=sum(x>0 for x in diff)))
    write_table(OUT/"summary.csv", output)


if __name__ == "__main__":
    with h5py.File(DATA, "r") as f:
        evaluate(f["validation"])
