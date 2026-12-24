"""Replay validation paths and compare A* tie breakers on paired starts."""
import json
import math
from collections import Counter
from statistics import mean
from random import Random
import h5py
from analyze_six import check, write_table
from audit_h import DATA, digest
from bench import panel
from heuristics import Heuristics
from neural_search import BASE, rows
from pilot import read
from search import Reference
from six import ROOT, get_board
from solvers import solve
from sr_evaluate import VIEWS
from sr_features import features
from sr_formula import compile_formula

P = ROOT / "results/phase5"


def priority(lower, estimate):
    # A bounded fractional part preserves integer g + H2 priority.
    if not math.isfinite(estimate):
        raise ValueError("invalid estimate")
    return lower + 0.5 * (1 - 1 / (1 + max(0., estimate)))


def identity(row):
    return row["panel"], int(row["seed"]), int(row["key"]), int(row["distance"])


def validate(board, ref, start, d, path):
    check(path[0] == start and board.goal(path[-1]) and len(path) > d, "endpoints")
    check(all(board.decode(y) in ref.neighbors(board.decode(x))
              for x, y in zip(path, path[1:])), "illegal move")
    return len(path) - 1 - d


def main():
    check(digest(DATA) == read(P/"plan.json")["inputs"]["data"], "dataset drift")
    selected = rows(P/"selected.csv")
    best = min(selected, key=lambda r: (float(r["macro_mae"]), int(r["complexity"]), r["equation"]))
    view = VIEWS[best["view"]]
    formula = compile_formula(best["equation"], view.stop - view.start)
    old = rows(P/"astar_runs.csv")
    replay = rows(ROOT/"results/phase4/astar_replay.csv")
    output = []
    with h5py.File(DATA, "r") as f:
        data = f["validation"]
        starts = panel(data)
        keys = list(map(identity, starts))
        check(keys == list(map(identity, rows(BASE/"panel.csv"))), "panel drift")
        def model(r):
            return r["view"], r["target"], r["fit_seed"], r["complexity"]
        check(len(set(map(model, selected))) == len(selected) == 30, "models")
        check(Counter((model(r), identity(r)) for r in old) ==
              Counter((model(s), k) for s in selected for k in keys), "missing pairs")
        check(Counter((r["h"], identity(r)) for r in replay) ==
              Counter((h, k) for h in ("H2","H4","ResNet","continuous") for k in keys), "controls")
        rng = Random(690000)
        for p in starts:
            _, seed, start, d = identity(p)
            b = get_board(json.loads(data[str(seed)].attrs["metadata"]))
            ref = Reference(b)
            gold, _ = ref.solve(b.decode(start))
            check(len(gold) == d + 1, "reference BFS")
            for r in old + replay:
                if identity(r) != identity(p):
                    continue
                extra = validate(b, ref, start, d, json.loads(r["path"]))
                check(int(r["optimal"]) == int(extra == 0) and
                      int(r.get("extra", extra)) == extra, "path score")
            h = Heuristics(b)
            def sr(k):
                return 0. if b.goal(k) else float(formula(features(b,k)[view]))
            methods = [
                ("H2", h.H2), ("H4", h.H4),
                ("H2_then_H2", lambda k: priority(h.H2(k), h.H2(k))),
                ("H2_then_H4", lambda k: priority(h.H2(k), h.H4(k))),
                ("H2_then_SR", lambda k: priority(h.H2(k), sr(k))),
                ("SR", lambda k: math.floor(max(0.,sr(k)) + .5))]
            rng.shuffle(methods)
            for name, fn in methods:
                result = solve(b, start, fn, "A*")
                extra = validate(b, ref, start, d, result.path)
                if name.startswith("H2"):
                    check(extra == 0, "lower bound regression")
                if name in ("H2","H4","SR"):
                    source = old if name == "SR" else replay
                    match = next(r for r in source if identity(r) == identity(p) and
                                 (model(r) == model(best) if name == "SR" else r["h"] == name))
                    check(result.expanded == int(match["expanded"]) and
                          list(result.path) == json.loads(match["path"]), "replay drift")
                output.append(dict(**p, method=name, expanded=result.expanded, extra=extra,
                                   ms=result.total_ns/1e6, path=json.dumps(result.path)))
    summaries = []
    for tag in ("max","random"):
        base = {identity(r):r["expanded"] for r in output if r["panel"] == tag and r["method"] == "H2"}
        for name in sorted(set(r["method"] for r in output)):
            group = [r for r in output if r["method"] == name and r["panel"] == tag]
            diff = [r["expanded"] - base[identity(r)] for r in group]
            summaries.append(dict(panel=tag, method=name, n=len(group),
                optimal=sum(r["extra"] == 0 for r in group), extra=sum(r["extra"] for r in group),
                expanded=mean(r["expanded"] for r in group), ms=mean(r["ms"] for r in group),
                fewer=sum(x<0 for x in diff), same=diff.count(0), more=sum(x>0 for x in diff)))
    write_table(P/"tie_runs.csv", output)
    write_table(P/"tie_summary.csv", summaries)


if __name__ == "__main__":
    main()

