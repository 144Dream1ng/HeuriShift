"""Single-use Phase 7 measurement. Default: validation-only rehearsal."""
import argparse
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import h5py
import numpy as np

import bench_fast6 as bench
from audit_h import digest
from phase6 import DATA, ROOT, Reference, check, get_board, panel, solve, validate

OUT = ROOT/"results/phase7"


def measure(f, folder, final):
    validation = f["validation"]
    starts = panel(validation)
    p = next(s for s in starts if s["panel"] == "max")
    b = get_board(json.loads(validation[str(p["seed"])].attrs["metadata"]))
    for method in bench.METHODS:
        r = solve(b, p["key"], bench.prepare(b, method), "A*")
        check(validate(b, Reference(b), p["key"], p["distance"], r.path)==0, "warmup")
    check(not folder.exists() and len(set(bench.METHODS)) == 7, "output or methods")
    if final:
        data = f["test"]
        check(set(data).isdisjoint(validation) and set(data).isdisjoint(f["train"]), "split")
    else:
        data = {str(s["seed"]): validation[str(s["seed"])] for s in starts[:12]}
    cases = panel(data)
    included = {str(s["seed"]) for s in cases}
    excluded = sorted(set(data)-included)
    check(all(not np.any(data[k][:]["distance"]) for k in excluded), "unexpected exclusion")
    meta = dict(data_sha256=digest(DATA), cpu="i5-12450H", platform=sys.platform, split="test" if final else "validation", components=len(data),
                excluded=excluded, n=len(included), starts=cases,
                python=sys.version.split()[0], numpy=np.__version__, warmup=p,
                methods=bench.METHODS, order_seed=720000, repeats=5)
    folder.mkdir(exist_ok=False)
    (folder/"manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    old = bench.OUT
    try:
        bench.OUT = folder
        bench.run(data)
    finally:
        bench.OUT = old
    print(meta["split"], meta["components"], meta["n"], len(cases)*35)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    check(sys.version_info[:3]==(3,12,4) and np.__version__=="2.5.5" and sys.platform=="win32", "env")
    check(digest(DATA)==json.loads((ROOT/"results/phase5/plan.json").read_text())["inputs"]["data"], "data")
    with h5py.File(DATA, "r") as f:
        if args.final:
            measure(f, OUT, True)
        else:
            with TemporaryDirectory() as tmp:
                measure(f, Path(tmp)/"preview", False)
