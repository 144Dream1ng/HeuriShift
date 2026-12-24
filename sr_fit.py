"""Run a single PySR fit for Phase 5 feature discovery."""

from pathlib import Path

import sympy as sp
from pysr import PySRRegressor


def fit_one(X, y, seed, seconds, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=False)

    model = PySRRegressor(
        binary_operators=["+", "-", "*", "/", "min", "max"],
        unary_operators=["abs", "square", "sqrtabs(x) = sqrt(abs(x))", "logabs1(x) = log1p(abs(x))"],
        extra_sympy_mappings={
            "sqrtabs": lambda x: sp.sqrt(sp.Abs(x)),
            "logabs1": lambda x: sp.log(1 + sp.Abs(x)),
        },
        elementwise_loss="L2DistLoss()",
        maxsize=255,
        maxdepth=32,
        parsimony=0.0,
        batching=True,
        batch_size=256,
        populations=8,
        ncycles_per_iteration=100,
        timeout_in_seconds=seconds,
        niterations=10000000,
        deterministic=True,
        parallelism="serial",
        random_state=seed,
        model_selection="accuracy",
        progress=False,
        verbosity=0,
        temp_equation_file=True,
        input_stream="devnull",
    )
    model.fit(X, y)
    candidates = model.equations_[["complexity", "loss", "equation"]]
    candidates.to_csv(outdir / "candidates.csv", index=False)
    return candidates