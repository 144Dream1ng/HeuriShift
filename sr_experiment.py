"""Fixed, paired PySR runs. Use the same frozen arrays for every condition."""
import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import pysr
from sr_fit import fit_one

ROOT = Path(__file__).resolve().parent
VIEWS = {"raw":slice(0,72), "designed":slice(72,79), "combined":slice(0,79)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--seconds",type=int,default=360)
    parser.add_argument("--seeds",type=int,default=5)
    parser.add_argument("--start",type=int,default=680000)
    args = parser.parse_args()
    if args.seconds<=0 or args.seeds<=0:
        parser.error("positive search budget and seed count required")
    folder = args.folder
    base = ROOT/"scratch/sr"
    inputs = json.loads((base/"inputs.json").read_text())
    for name in ("train.npy","direct.npy","teacher.npy","ids.npy"):
        if sha256((base/name).read_bytes()).hexdigest()!=inputs["arrays"][name]:
            raise ValueError(name)
    x = np.load(base/"train.npy")
    targets = {t:np.load(base/f"{t}.npy") for t in ("direct","teacher")}
    schedule = []
    for seed in range(args.start,args.start+args.seeds):
        runs = [(v,t,seed) for v in VIEWS for t in targets]
        Random(seed).shuffle(runs)
        schedule.extend(runs)
    plan = dict(inputs=inputs,seconds_per_fit=args.seconds,schedule=schedule,
                pysr=pysr.__version__,julia=str(pysr.jl.seval("VERSION")),
                hashes={f:sha256((ROOT/f).read_bytes()).hexdigest() for f in ("sr_experiment.py","sr_fit.py")})
    folder.mkdir(exist_ok=True,parents=True)
    manifest = folder/"plan.json"
    if manifest.exists() and json.loads(manifest.read_text())!=json.loads(json.dumps(plan)):
        raise ValueError("run configuration changed")
    manifest.write_text(json.dumps(plan,indent=2))
    print("warm-up outside measured runs",flush=True)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        fit_one(x[::8,72:],targets["direct"][::8],779999,3,Path(tmp)/"warmup")
    for v,t,s in schedule:
        out = folder/f"{v}_{t}_{s}"
        if (out/"done.json").exists():
            continue
        if out.exists():
            raise ValueError(f"inspect interrupted run {out} before resuming")
        print("start",out.name,flush=True)
        start = perf_counter()
        table = fit_one(np.ascontiguousarray(x[:,VIEWS[v]]),targets[t],s,args.seconds,out)
        stats = dict(elapsed_s=perf_counter()-start,candidates=len(table),
                     min_loss=float(table.loss.min()), largest=int(table.complexity.max()))
        (out/"done.json").write_text(json.dumps(stats,indent=2))
        print(out.name,stats,flush=True)
        del table
        gc.collect()
        pysr.jl.seval("GC.gc()")


if __name__=="__main__":
    main()
