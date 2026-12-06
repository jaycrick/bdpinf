r"""Benchmark the unknown-spine age term: two densities against the closed-form ratio.

``two-densities`` evaluates $\ln f$ and $\ln f^*$ and subtracts them;
``ratio`` evaluates $\ln f$ and
$\ln(f^*/f) = \ln(\mathcal W(T) - 1) + \ln(I(T) - I(s)) - \ln(1 + I(s))$
in one pass (:func:`bdpinf.models.math_general.non_spine_log_density_and_spine_ratio`).
For each backend and number of ages it reports compile time and the median run
time of the jitted value, gradient and Hessian of the age term as a function of
the log rates, and the largest difference between the two.

Usage
-----
    uv run python scripts/bench_spine_ratio.py
    uv run python scripts/bench_spine_ratio.py --quick
    uv run python scripts/bench_spine_ratio.py --out _output/bench_spine_ratio.json
"""

import argparse
import json
import os
import statistics
import time
from collections.abc import Callable
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

from bdpinf.models import math_general as mg
from bdpinf.models.rate_functions import (
    PiecewiseConstantRate,
    PiecewiseLinearRate,
    RateFunction,
)

jax.config.update("jax_enable_x64", True)

END = 10.0


def _rates(name: str, log_values: jax.Array) -> tuple[RateFunction, RateFunction]:
    values = jnp.exp(log_values)
    half = values.shape[0] // 2
    if name.startswith("constant"):
        times = jnp.linspace(END / half, END, half)
        return (
            PiecewiseConstantRate(values[:half], times),
            PiecewiseConstantRate(values[half:], times),
        )
    times = jnp.linspace(END / (half - 1), END, half - 1)
    return (
        PiecewiseLinearRate.continuous(values[:half], times),
        PiecewiseLinearRate.continuous(values[half:], times),
    )


def _age_term(name: str, ages: jax.Array, *, ratio: bool) -> Callable:
    def term(log_values: jax.Array) -> jax.Array:
        terms = mg.terms_for(*_rates(name, log_values))
        if ratio:
            log_f, a = mg.non_spine_log_density_and_spine_ratio(terms, ages)
        else:
            log_f, log_spine = mg.age_log_densities(terms, ages)
            a = log_spine - log_f
        return log_f.sum() - jnp.log(ages.shape[0]) + jax.nn.logsumexp(a)

    return term


def _time(fn: Callable, x: jax.Array, repeats: int) -> tuple[float, float]:
    start = time.perf_counter()
    jax.block_until_ready(fn(x))
    compile_s = time.perf_counter() - start
    runs = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(fn(x))
        runs.append(time.perf_counter() - start)
    return compile_s, statistics.median(runs)


CASES = {
    # name: (log birth values then log death values)
    "constant-1": np.log([0.7, 0.4]),
    "constant-8": np.log(
        [0.9, 0.8, 0.7, 0.6, 0.6, 0.7, 0.8, 0.9, 0.3, 0.4, 0.5, 0.5, 0.4, 0.3, 0.3, 0.4]
    ),
    "linear-3": np.log([0.9, 0.6, 0.8, 0.3, 0.5, 0.4]),
}


def main() -> None:
    """Run the benchmark and print a table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="fewer sizes and repeats")
    parser.add_argument("--out", type=Path, help="write the results as JSON")
    args = parser.parse_args()
    sizes = (256, 4096) if args.quick else (64, 1024, 16384)
    repeats = 20 if args.quick else 100
    rng = np.random.default_rng(1)
    results = []
    header = (
        f"{'case':<11} {'n':>6} {'deriv':<5} {'variant':<14}"
        f" {'compile s':>9} {'run ms':>9}"
    )
    print(header)
    print("-" * len(header))
    for name, log_values in CASES.items():
        x = jnp.asarray(log_values)
        for n in sizes:
            ages = jnp.asarray(np.sort(rng.uniform(0.0, END * 0.999, n)))
            values = {}
            for deriv, transform in (
                ("value", lambda f: f),
                ("grad", jax.grad),
                ("hess", jax.hessian),
            ):
                for variant, ratio in (("two-densities", False), ("ratio", True)):
                    fn = jax.jit(transform(_age_term(name, ages, ratio=ratio)))
                    compile_s, run_s = _time(fn, x, repeats)
                    values[deriv, variant] = np.asarray(fn(x))
                    results.append(
                        {
                            "case": name,
                            "n": n,
                            "deriv": deriv,
                            "variant": variant,
                            "compile_s": compile_s,
                            "run_s": run_s,
                        }
                    )
                    print(
                        f"{name:<11} {n:>6} {deriv:<5} {variant:<14}"
                        f" {compile_s:>9.3f} {1e3 * run_s:>9.3f}"
                    )
                diff = np.max(
                    np.abs(values[deriv, "ratio"] - values[deriv, "two-densities"])
                )
                print(f"{'':<11} {'':>6} {deriv:<5} max |diff| = {diff:.2e}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
