"""Conditional check on the Phase 3 H4 overestimates, kept separate from both panels."""
import json
import h5py
from compare_ties import (BASE, DATA, P, Heuristics, Reference, check, digest, get_board,
                          priority, read, rows, solve, validate, write_table)


def main():
    check(digest(DATA) == read(P/"plan.json")["inputs"]["data"], "dataset")
    cases = [r for r in rows(BASE.parent/"h4_stress.csv") if r["algorithm"] == "A*"]
    check(len({(r["seed"], r["key"]) for r in cases}) == len(cases) == 793, "cases")
    out = []
    with h5py.File(DATA, "r") as f:
        for seed in sorted({r["seed"] for r in cases}):
            data = f["validation"][seed]
            b = get_board(json.loads(data.attrs["metadata"]))
            ref, h = Reference(b), Heuristics(b)
            dist = dict(map(tuple, data[:].tolist()))
            for row in cases:
                if row["seed"] != seed:
                    continue
                k, d = int(row["key"]), int(row["distance"])
                check(dist[k] == d and h.H4(k) > d, "stress condition")
                item = dict(seed=seed, key=k, distance=d, H4_extra=int(row["length"])-d)
                for name, fn in (("H2",h.H2), ("H2_then_H2",lambda j: priority(h.H2(j), h.H2(j))),
                                 ("H2_then_H4",lambda j: priority(h.H2(j), h.H4(j)))):
                    res = solve(b,k,fn,"A*")
                    check(validate(b,ref,k,d,res.path) == 0, name)
                    item[name] = res.expanded
                out.append(item)
    write_table(P/"tie_stress.csv", out)
    print(len(out), sum(r["H4_extra"]>0 for r in out),
          [sum(r[n] for r in out) for n in ("H2","H2_then_H2","H2_then_H4")])


if __name__ == "__main__":
    main()
