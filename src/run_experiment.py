"""Full sweep: (equation x noise level x sample size), repeated per rep.

Resumable — every completed run is appended to results/sweep.csv immediately,
and re-running this script skips (equation, noise_pct, n_samples, rep)
combinations already present in that file.

Usage:
    python src/run_experiment.py
    python src/run_experiment.py --equations hookes_law free_fall --noise-levels 0 5 20 --reps 3
"""

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import sympy as sp

from data_gen import EQUATIONS, generate_dataset, generate_clean_data
from recovery import exact_recovery, approximate_recovery, expression_complexity

DEFAULT_NOISE_LEVELS = [0, 1, 2, 5, 10, 15, 20, 30]
DEFAULT_SAMPLE_SIZES = [1000]  # secondary axis: pass --sample-sizes 50 200 1000
DEFAULT_REPS = 15
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "sweep.csv")

FIELDS = [
    "equation", "tier", "noise_pct", "n_samples", "rep", "seed",
    "exact_recovery", "r2", "approx_recovery", "best_expr", "best_expr_complexity",
    "fit_error", "wall_time_sec",
]


def _init_worker():
    # Each worker process starts its own Julia/PySR backend. Cap its internal
    # thread usage to 1 so N concurrent workers don't oversubscribe cores
    # beyond the N we intentionally chose (PySR itself stays parallelism=
    # "serial"/deterministic per-run — this is about BLAS/Julia's own
    # default multithreading, which is separate from that setting).
    for var in ("JULIA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"


def _seed_for(equation, noise_pct, n_samples, rep):
    # Deterministic per-run seed so resumed sweeps reproduce identical data.
    key = f"{equation}|{noise_pct}|{n_samples}|{rep}"
    return abs(hash(key)) % (2 ** 32 - 1)


def _load_completed(path):
    if not os.path.exists(path):
        return set()
    df = pd.read_csv(path)
    return set(
        zip(df["equation"], df["noise_pct"], df["n_samples"], df["rep"])
    )


def _append_row(path, row):
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_one(equation_name, noise_pct, n_samples, rep, niterations):
    from pysr import PySRRegressor  # deferred: slow import, only needed here

    spec = EQUATIONS[equation_name]
    seed = _seed_for(equation_name, noise_pct, n_samples, rep)
    rng = np.random.default_rng(seed)

    var_names = list(spec["variables"].keys())
    inputs, y_clean, y_noisy = generate_dataset(equation_name, n_samples, noise_pct, rng)
    X_train = pd.DataFrame({v: inputs[v] for v in var_names})

    # Fresh, unseen, noise-free sample for the approximate-recovery check.
    heldout_rng = np.random.default_rng(seed + 1)
    heldout_inputs, y_heldout_clean = generate_clean_data(equation_name, max(200, n_samples // 5), heldout_rng)
    X_heldout = pd.DataFrame({v: heldout_inputs[v] for v in var_names})

    t0 = time.time()
    model = PySRRegressor(
        niterations=niterations,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["exp", "cos", "sin", "sqrt"],
        maxsize=25,
        verbosity=0,
        progress=False,
        random_state=seed,
        deterministic=True,
        parallelism="serial",
    )
    model.fit(X_train, y_noisy)
    wall_time = time.time() - t0

    best_expr = model.sympy()
    y_pred_heldout = model.predict(X_heldout)
    r2, approx_ok = approximate_recovery(y_pred_heldout, y_heldout_clean)

    is_exact = exact_recovery(
        spec["sympy_expr"], best_expr, spec["sympy_vars"], spec["variables"], rng,
    )
    complexity = expression_complexity(best_expr)
    fit_error = float(np.mean((model.predict(X_train) - y_noisy) ** 2))

    return {
        "equation": equation_name,
        "tier": spec["tier"],
        "noise_pct": noise_pct,
        "n_samples": n_samples,
        "rep": rep,
        "seed": seed,
        "exact_recovery": is_exact,
        "r2": r2,
        "approx_recovery": approx_ok,
        "best_expr": str(best_expr),
        "best_expr_complexity": complexity,
        "fit_error": fit_error,
        "wall_time_sec": wall_time,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--equations", nargs="*", default=list(EQUATIONS.keys()))
    parser.add_argument("--noise-levels", nargs="*", type=float, default=DEFAULT_NOISE_LEVELS)
    parser.add_argument("--sample-sizes", nargs="*", type=int, default=DEFAULT_SAMPLE_SIZES)
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--niterations", type=int, default=40)
    parser.add_argument("--output", default=RESULTS_PATH)
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Run this many (equation, noise, rep) combinations concurrently, "
             "each in its own process. Each run stays internally serial and "
             "deterministic (PySR requires parallelism='serial' for that) — "
             "this parallelizes across independent runs, not within one.",
    )
    args = parser.parse_args()

    completed = _load_completed(args.output)
    pending = [
        (equation_name, n_samples, noise_pct, rep)
        for equation_name in args.equations
        for n_samples in args.sample_sizes
        for noise_pct in args.noise_levels
        for rep in range(args.reps)
        if (equation_name, noise_pct, n_samples, rep) not in completed
    ]
    total = len(args.equations) * len(args.noise_levels) * len(args.sample_sizes) * args.reps
    skipped = total - len(pending)
    if skipped:
        print(f"skipping {skipped}/{total} already-completed combinations")

    if args.workers <= 1:
        for done, (equation_name, n_samples, noise_pct, rep) in enumerate(pending, 1):
            print(f"[{done}/{len(pending)}] running: {(equation_name, noise_pct, n_samples, rep)}")
            row = run_one(equation_name, noise_pct, n_samples, rep, args.niterations)
            _append_row(args.output, row)
        return

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        futures = {
            pool.submit(run_one, equation_name, noise_pct, n_samples, rep, args.niterations): (
                equation_name, noise_pct, n_samples, rep,
            )
            for equation_name, n_samples, noise_pct, rep in pending
        }
        for done, future in enumerate(as_completed(futures), 1):
            key = futures[future]
            row = future.result()
            _append_row(args.output, row)
            print(f"[{done}/{len(pending)}] done: {key}")


if __name__ == "__main__":
    main()
