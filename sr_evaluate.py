"""Select a formula per run on validation, then benchmark online A* on both panels."""
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

from analyze_six import check, write_table
from audit_h import DATA, digest
from neural_search import BASE, rows
from pilot import read, save
from search import Reference
from six import ROOT, get_board
from solvers import solve
from sr_features import features
from sr_formula import compile_formula

VIEWS = {"raw": slice(0,72), "designed": slice(72,79), "combined": slice(0,79)}


def score(equation, x, d, groups, counts):
    f = compile_formula(equation, x.shape[1], vector=True)
    with np.errstate(all="raise", under="ignore"):
        y = np.broadcast_to(f(x.T), d.shape)
        check(np.isfinite(y).all(), "nonfinite prediction")
        h = np.where(d == 0, 0., np.floor(np.maximum(y, 0.) + .5))
        errors = np.abs(h - d)
        means = np.bincount(groups, weights=errors) / counts
        return dict(macro_mae=float(means.mean()), mae=float(errors.mean()),
                    over=float((h > d).mean()), exact=float((h == d).mean()))


def select(folder, plan):
    base = ROOT/"scratch/sr"
    for name in ("validation.npy","validation_ids.npy"):
        check(digest(base/name) == plan["inputs"]["arrays"][name], name)
    x = np.load(base/"validation.npy", mmap_mode="r")
    labels = np.load(base/"validation_ids.npy")
    check(x.shape == (len(labels),79), "input dimensions")
    _, groups, counts = np.unique(labels["seed"], return_inverse=True, return_counts=True)
    groups = groups.ravel()
    print("validation", len(labels), "components", len(counts), flush=True)
    scores, selected = [], []
    for view, target, seed in plan["schedule"]:
        run = folder/f"{view}_{target}_{seed}"
        candidates = rows(run/"candidates.csv")
        check(len(candidates) == read(run/"done.json")["candidates"], "incomplete fit")
        valid = []
        for item in candidates:
            row = dict(view=view, target=target, fit_seed=seed, complexity=int(item["complexity"]),
                       equation=item["equation"], macro_mae=None, mae=None, over=None,
                       exact=None, error="")
            try:
                row.update(score(item["equation"], x[:,VIEWS[view]], labels["distance"], groups, counts))
                valid.append(row)
            except (ArithmeticError, ValueError) as exc:
                row["error"] = str(exc)
            scores.append(row)
        check(valid, f"no usable formula in {run}")
        selected.append(min(valid, key=lambda r: (r["macro_mae"], r["complexity"], r["equation"])))
    write_table(folder/"scores.csv", scores)
    write_table(folder/"selected.csv", selected)
    return selected


def benchmark(folder, selected):
    panel = rows(BASE/"panel.csv")
    summary, runs = [], []
    with h5py.File(DATA) as data:
        boards = {s:get_board(json.loads(data["validation"][s].attrs["metadata"]))
                  for s in {p["seed"] for p in panel}}
        for winner in selected:
            view = VIEWS[winner["view"]]
            f = compile_formula(winner["equation"], view.stop - view.start)
            tag = {k:winner[k] for k in ("view","target","fit_seed","complexity")}
            batch = []
            for p in panel:
                b = boards[p["seed"]]
                start, d = int(p["key"]), int(p["distance"])

                def h(key):
                    if b.goal(key):
                        return 0
                    return math.floor(max(0., f(features(b,key)[view])) + .5)

                result = solve(b, start, h, "A*")
                path = result.path
                check(path and path[0] == start and b.goal(path[-1]) and len(path)>d, "invalid path")
                ref = Reference(b)
                check(all(b.decode(y) in ref.neighbors(b.decode(x)) for x,y in zip(path,path[1:])), "step")
                batch.append(dict(**tag, **p, optimal=int(len(path)==d+1), extra=len(path)-1-d,
                                  expanded=result.expanded, calls=result.calls, total_ns=result.total_ns,
                                  eval_ns=result.eval_ns, path=json.dumps(path)))
            runs.extend(batch)
            for name in ("max","random"):
                subset = [r for r in batch if r["panel"] == name]
                summary.append(dict(**tag, panel=name, puzzles=len(subset),
                                    **{k:sum(r[k] for r in subset) for k in ("optimal","extra","expanded")},
                                    mean_ms=sum(r["total_ns"] for r in subset)/len(subset)/1e6))
            print(summary[-2], flush=True)
            write_table(folder/"astar_runs.csv", runs)
            write_table(folder/"astar_summary.csv", summary)


def main(folder):
    plan = read(folder/"plan.json")
    check(digest(DATA) == plan["inputs"]["data"], "dataset changed")
    check(digest("sr_features.py") == plan["inputs"]["features"], "features changed")
    check(digest("solvers.py") == read(BASE/"protocol.json")["sha256"]["solvers.py"], "solver changed")
    check(digest(BASE/"panel.csv") == read(ROOT/"results/phase4/search_plan.json")["panel_sha256"],
          "panel changed")
    save(folder/"evaluation.json", dict(split="validation", selection="minimum component mean MAE",
        ties=["complexity","equation"], rounding="nonnegative half up, goals forced to zero",
        sha256={k:digest(k) for k in ("sr_evaluate.py","sr_formula.py","sr_features.py","solvers.py")}))
    benchmark(folder, select(folder, plan))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
