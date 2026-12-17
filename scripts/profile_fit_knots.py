r"""Profile ``fit_knots``: where the time goes in a free-knot search.

Reports to JSON, for one case:

``timing``
    Wall time in total and per search method.
``counts``
    Inner fits (``fit_at`` and joint), ``profile`` calls and cache hits.
``fits``
    Per inner fit: wall time, Newton iterations, whether the constrained
    post-step ran and its time, and the JAX compilations it triggered.
``compile``
    JAX compilations and compile seconds, from ``jax.monitoring`` listeners.
``bench``
    One jitted likelihood evaluation, and the gradient and Hessian, for the
    piecewise-linear, pchip, natural-cubic and clamped-cubic models at the
    same knots.

A case is a ``.pkl`` file (below) or an ``.npz`` file with ``ages``
(all groups concatenated),
``group_sizes``, ``spine_ages`` (one per group, NaN for none), ``end_time``,
``spec`` (a JSON string) and optionally ``warm_start`` (a natural parameter
vector of the model).
The spec holds ``kind`` (``pl``, ``pchip``, ``cubic_natural`` or
``cubic_clamped``), ``k``, and optionally ``death_kind``, ``bounds``,
``min_spacing``, ``min_birth``, ``min_death``, ``fixed`` and ``equal``.

A ``.pkl`` case, written by a downstream exporter, is a pickled dict holding the
real objects of a ladder fit: ``data`` (an ``AgeData`` or a list of them), ``model``,
``constraints``, ``warm_start`` (natural parameters in ``model.names`` order),
optionally ``starts`` and ``start_rates``, ``fit_kwargs`` (keywords for
``fit_knots``, e.g. ``thorough``, ``seed``, ``condition_on_survival``, ``n_nodes``),
``stored_log_likelihood``, ``record_id`` and ``source``.
Its model, constraints and keywords are used as they are, except that
``--method`` (default ``brent``) overrides ``thorough``; the micro-benchmark is skipped.
The classes it holds must be importable, so put the downstream ``src`` on
``PYTHONPATH`` when loading it.
``--evaluate-only`` prints the log-likelihood at ``warm_start`` beside the stored one.

Usage
-----
    uv run python scripts/profile_fit_knots.py --synthetic --kind pchip --k 2 \\
        --max-sweeps 1 --out _output/profile.json
    uv run python scripts/profile_fit_knots.py --case case.npz --evaluate-only
"""

import argparse
import contextlib
import cProfile
import dataclasses
import json
import os
import pickle
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.monitoring
import jax.numpy as jnp
import numpy as np

from bdpinf.inference import AgeData, BirthDeathModel, Constraints, fit, fit_knots
from bdpinf.inference import fitting as fitting_module
from bdpinf.inference import knots as knots_module
from bdpinf.inference.fitting import DEFAULT_HESSIAN_MODE
from bdpinf.inference.rate_models import FreeKnots
from bdpinf.models.math_general import DEFAULT_NODES
from bdpinf.models.rate_functions import PiecewiseConstantRate
from bdpinf.simulation import simulate_ages_from_rates

jax.config.update("jax_enable_x64", True)

_prepare_problem = fitting_module._prepare_problem  # noqa: SLF001  # profiles fitting internals

KINDS = ("pl", "pchip", "cubic_natural", "cubic_clamped")
_COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"
_TRACE_EVENT = "/jax/core/compile/jaxpr_trace_duration"


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def synthetic_case(kind: str, k: int, seed: int) -> dict[str, Any]:
    """Simulate a small case: the birth rate drops at 50 of 100."""
    end = 100.0
    times = jnp.array([50.0, end])
    birth = PiecewiseConstantRate(jnp.array([0.05, 0.015]), times)
    death = PiecewiseConstantRate(jnp.array([0.01, 0.01]), times)
    rng = np.random.default_rng(seed)
    groups = [simulate_ages_from_rates(birth, death, rng) for _ in range(4)]
    ages = [np.asarray(g.non_spine_ages, dtype=np.float64) for g in groups]
    return {
        "ages": np.concatenate(ages),
        "group_sizes": np.array([len(a) for a in ages]),
        "spine_ages": np.array([float(g.spine_age) for g in groups]),
        "end_time": end,
        "spec": {"kind": kind, "k": k},
        "warm_start": None,
    }


def save_case(case: dict[str, Any], path: Path) -> None:
    """Write ``case`` in the ``.npz`` layout described in the module docstring."""
    extra = {}
    if case["warm_start"] is not None:
        extra["warm_start"] = np.asarray(case["warm_start"], dtype=np.float64)
    np.savez(
        path,
        ages=case["ages"],
        group_sizes=case["group_sizes"],
        spine_ages=case["spine_ages"],
        end_time=case["end_time"],
        spec=json.dumps(case["spec"]),
        **extra,
    )


def load_case(path: Path) -> dict[str, Any]:
    """Read a case written by :func:`save_case` (or an exporter)."""
    with np.load(path, allow_pickle=False) as z:
        return {
            "ages": np.asarray(z["ages"], dtype=np.float64),
            "group_sizes": np.asarray(z["group_sizes"], dtype=int),
            "spine_ages": np.asarray(z["spine_ages"], dtype=np.float64),
            "end_time": float(z["end_time"]),
            "spec": json.loads(str(z["spec"])),
            "warm_start": np.asarray(z["warm_start"]) if "warm_start" in z else None,
        }


def load_pickle_case(path: Path) -> dict[str, Any]:
    """Read a pickled case (see the module docstring)."""
    with path.open("rb") as fh:
        case = pickle.load(fh)  # cases are written by our own exporters
    case["spec"] = {"kind": case.get("record_id", "pickle"), "k": case["model"].n_knots}
    case["pickle"] = True
    return case


def case_groups(case: dict[str, Any]) -> list[AgeData]:
    """Return the data of a case as a list of independent groups."""
    data = case["data"]
    return list(data) if isinstance(data, list | tuple) else [data]


def build_data(case: dict[str, Any]) -> AgeData:
    """Build the :class:`AgeData` of the case (spines are NaN when unknown)."""
    parts = np.split(case["ages"], np.cumsum(case["group_sizes"])[:-1])
    spine = case["spine_ages"]
    return AgeData.from_groups(
        parts,
        case["end_time"],
        spine_ages=None if np.all(np.isnan(spine)) else spine,
    )


def build_model(spec: dict[str, Any], end_time: float, kind: str, k: int) -> Any:
    """Build the free-knot model of the spec, with family ``kind`` and ``k`` knots."""
    knots = FreeKnots(
        k,
        end_time,
        bounds=spec.get("bounds"),
        min_spacing=spec.get("min_spacing", 0.0),
    )
    lows = {"min_birth": spec.get("min_birth", 0.0)}
    lows["min_death"] = spec.get("min_death", 0.0)
    if kind == "pl":
        return BirthDeathModel.piecewise_linear(knots, **lows)
    return BirthDeathModel.spline(knots, kind, spec.get("death_kind", "linear"), **lows)


# ---------------------------------------------------------------------------
# Instrumentation
# ---------------------------------------------------------------------------


class Recorder:
    """Collects compile events, inner fits and post-step times of one run."""

    def __init__(self) -> None:
        self.compiles = 0
        self.compile_seconds = 0.0
        self.traces = 0
        self.trace_seconds = 0.0
        self.fits: list[dict[str, Any]] = []
        self.profile_calls = {"fit": 0, "hit": 0, "infeasible": 0, "failed": 0}
        self._steps: list[tuple[bool, float]] = []
        self._mark = (0, 0.0)

    def on_duration(self, event: str, seconds: float, **_: Any) -> None:
        """``jax.monitoring`` duration listener."""
        if event == _COMPILE_EVENT:
            self.compiles += 1
            self.compile_seconds += seconds
        elif event == _TRACE_EVENT:
            self.traces += 1
            self.trace_seconds += seconds

    def wall_step_done(self, ran: bool, seconds: float) -> None:
        """Record one post-step check, from the patched ``_wall_step``."""
        self._steps.append((ran, seconds))

    def profile_call(self, outcome: str) -> None:
        """Probe hook: a placement was requested."""
        self.profile_calls[outcome] += 1

    def fit_done(self, kind: str, seconds: float, result: Any) -> None:
        """Probe hook: an inner fit finished."""
        ran = any(r for r, _ in self._steps)
        step_seconds = sum(s for _, s in self._steps)
        self._steps = []
        n, sec = self.compiles, self.compile_seconds
        self.fits.append(
            {
                "kind": kind,
                "seconds": seconds,
                "n_iter": int(result.n_iter),
                "log_likelihood": float(result.log_likelihood),
                "post_step_ran": ran,
                "post_step_seconds": step_seconds,
                "at_guard": bool(result.at_guard),
                "converged": bool(result.converged),
                "params": {n: float(v) for n, v in result.params.items()},
                "compiles": n - self._mark[0],
                "compile_seconds": sec - self._mark[1],
            }
        )
        self._mark = (n, sec)


def install(recorder: Recorder) -> Callable[[], None]:
    """Install the recorder and return a function that restores the originals."""
    jax.monitoring.register_event_duration_secs_listener(recorder.on_duration)
    original = fitting_module._wall_step  # noqa: SLF001

    def wall_step(*args: Any, **kwargs: Any) -> Any:
        began = time.perf_counter()
        state = original(*args, **kwargs)
        recorder.wall_step_done(state.outcome is not None, time.perf_counter() - began)
        return state

    fitting_module._wall_step = wall_step  # noqa: SLF001
    knots_module._probe = recorder  # noqa: SLF001

    def restore() -> None:
        fitting_module._wall_step = original  # noqa: SLF001
        knots_module._probe = None  # noqa: SLF001
        jax.monitoring.unregister_event_duration_listener(recorder.on_duration)

    return restore


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def search_inputs(
    case: dict[str, Any], model: Any, args: argparse.Namespace
) -> tuple[Constraints, dict[str, Any]]:
    """Return the constraints and ``fit_knots`` keywords of a case."""
    if case.get("pickle"):
        kwargs: dict[str, Any] = {"seed": args.seed, "workers": 1, **case["fit_kwargs"]}
        if case.get("starts"):
            kwargs["starts"] = list(case["starts"])
            kwargs["start_rates"] = list(case["start_rates"])
        if args.cold:
            for key in ("init", "starts", "start_rates"):
                kwargs.pop(key, None)
        return case["constraints"], kwargs
    spec = case["spec"]
    constraints = Constraints(fixed=spec.get("fixed", {}), equal=spec.get("equal", []))
    kwargs = {"seed": args.seed, "workers": 1}
    warm = case["warm_start"]
    if warm is not None and len(warm) == len(model.names):
        n_rates = model.n_birth + model.n_death
        kwargs["starts"] = [np.asarray(warm)[n_rates:]]
        kwargs["start_rates"] = [np.asarray(warm)]
    return constraints, kwargs


def run_search(
    data: AgeData, model: Any, case: dict[str, Any], args: argparse.Namespace
) -> tuple[Any, dict[str, Any]]:
    """Run ``fit_knots`` under the recorder; return the result and the report."""
    constraints, kwargs = search_inputs(case, model, args)
    if args.search_nodes is not None:
        kwargs["search_nodes"] = args.search_nodes or None
    saved = (knots_module._THOROUGH_METHODS, knots_module._MAX_BRENT_SWEEPS)  # noqa: SLF001
    if args.method != "default":
        kwargs["thorough"] = True
        knots_module._THOROUGH_METHODS = (args.method,)  # noqa: SLF001
    if args.max_sweeps is not None:
        knots_module._MAX_BRENT_SWEEPS = args.max_sweeps  # noqa: SLF001

    recorder = Recorder()
    restore = install(recorder)
    profiler = cProfile.Profile() if args.cprofile else None
    trace = (
        jax.profiler.trace(str(args.jax_trace))
        if args.jax_trace
        else contextlib.nullcontext()
    )
    try:
        began = time.perf_counter()
        with trace:
            if profiler:
                profiler.enable()
            result = fit_knots(data, model, constraints=constraints, **kwargs)
            if profiler:
                profiler.disable()
        total = time.perf_counter() - began
    finally:
        restore()
        knots_module._THOROUGH_METHODS, knots_module._MAX_BRENT_SWEEPS = saved  # noqa: SLF001
    if profiler:
        profiler.dump_stats(str(args.cprofile))
    inner = recorder.fits
    report = {
        "timing": {
            "total_seconds": total,
            "inner_fit_seconds": sum(f["seconds"] for f in inner),
            "methods": {
                name: {
                    "seconds": r.seconds,
                    "n_fits": r.n_fits,
                    "log_likelihood": r.log_likelihood,
                }
                for name, r in result.method_results.items()
            },
            "winner": result.method,
        },
        "counts": {
            "inner_fits": len(inner),
            "fit_at": sum(f["kind"] == "fit_at" for f in inner),
            "joint": sum(f["kind"] == "joint" for f in inner),
            "profile_calls": sum(recorder.profile_calls.values()),
            "profile_fits": recorder.profile_calls["fit"],
            "cache_hits": recorder.profile_calls["hit"],
            "infeasible": recorder.profile_calls["infeasible"],
            "failed": recorder.profile_calls["failed"],
            "post_step_runs": sum(f["post_step_ran"] for f in inner),
            "post_step_seconds": sum(f["post_step_seconds"] for f in inner),
            "newton_iterations": sum(f["n_iter"] for f in inner),
        },
        "compile": {
            "count": recorder.compiles,
            "seconds": recorder.compile_seconds,
            "traces": recorder.traces,
            "trace_seconds": recorder.trace_seconds,
        },
        "fits": inner,
        "result": {
            "log_likelihood": result.log_likelihood,
            "knot_times": [float(t) for t in result.knot_times],
            "search_nodes": result.search_nodes,
            "node_fallback": result.node_fallback,
            "params": {n: float(v) for n, v in result.fit.params.items()},
        },
    }
    return result, report


def _median_ms(fn: Callable[[], Any], repeats: int) -> float:
    times = []
    for _ in range(repeats):
        began = time.perf_counter()
        jax.block_until_ready(fn())
        times.append((time.perf_counter() - began) * 1e3)
    return statistics.median(times)


def bench_evaluation(
    data: AgeData, case: dict[str, Any], knot_times: np.ndarray, repeats: int
) -> dict[str, Any]:
    """Time one jitted likelihood, gradient and Hessian per family at fixed knots."""
    spec = case["spec"]
    fixed = {f"tau{i}": float(t) for i, t in enumerate(knot_times)}
    out: dict[str, Any] = {}
    for kind in KINDS:
        model = build_model(spec, case["end_time"], kind, len(knot_times))
        constraints = Constraints(fixed=fixed)
        start = fit(
            data,
            model,
            constraints=constraints,
            compute_covariance=False,
            constrained=False,
            max_iter=2,  # a point to evaluate at; the fit itself is not timed
        )
        compiled = constraints.compile(model.params)
        problem = _prepare_problem(
            [data],
            model,
            compiled,
            condition_on_survival=True,
            n_nodes=DEFAULT_NODES,
            pad_to_bucket=True,
            hessian_mode=DEFAULT_HESSIAN_MODE,
            tol=1e-6,
        )
        x = jnp.asarray(compiled.reduce(start.natural))
        entry: dict[str, Any] = {"n_free": int(x.shape[0])}
        for name, fn in (
            ("value", problem.nll),
            ("value_and_grad", problem.value_and_grad),
            ("hessian", problem.hessian),
        ):
            began = time.perf_counter()
            jax.block_until_ready(fn(x))
            entry[f"{name}_first_call_seconds"] = time.perf_counter() - began
            entry[f"{name}_ms"] = _median_ms(lambda fn=fn, x=x: fn(x), repeats)
        out[kind] = entry
    return out


def evaluate_warm_start(
    data: AgeData | list[AgeData],
    model: Any,
    warm: np.ndarray | None,
    constraints: Constraints | None = None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Log-likelihood at the case's warm start (checks an exported case).

    ``options`` may carry the ``condition_on_survival`` and ``n_nodes`` of the fit.
    """
    if warm is None or len(warm) != len(model.names):
        return {"log_likelihood": None}
    options = options or {}
    compiled = (constraints or Constraints()).compile(model.params)
    problem = _prepare_problem(
        list(data) if isinstance(data, list | tuple) else [data],
        model,
        compiled,
        condition_on_survival=options.get("condition_on_survival", True),
        n_nodes=options.get("n_nodes", DEFAULT_NODES),
        pad_to_bucket=True,
        hessian_mode=options.get("hessian_mode", DEFAULT_HESSIAN_MODE),
        tol=1e-6,
    )
    nll = problem.nll(jnp.asarray(compiled.reduce(np.asarray(warm))))
    return {"log_likelihood": -float(nll)}


_NODE_SWEEP = (8, 12, 16, 24, 32, 48, 64)


def bench_case(case: dict[str, Any], repeats: int) -> dict[str, Any]:
    """Time nll, gradient and Hessian at a pickle case's warm start, no search.

    Also sweeps ``n_nodes``: the log-likelihood difference from the case's own
    node count and the gradient and Hessian times at each.
    The number of quadrature segments is not reported (not cheaply available).
    """
    model, warm = case["model"], case["warm_start"]
    options = case.get("fit_kwargs", {})
    compiled = (case.get("constraints") or Constraints()).compile(model.params)
    groups = case_groups(case)
    x = jnp.asarray(compiled.reduce(np.asarray(warm)))
    base_nodes = int(options.get("n_nodes", DEFAULT_NODES))
    base_mode = options.get("hessian_mode", DEFAULT_HESSIAN_MODE)

    def problem(n_nodes: int, hessian_mode: str = base_mode) -> Any:
        return _prepare_problem(
            groups,
            model,
            compiled,
            condition_on_survival=options.get("condition_on_survival", True),
            n_nodes=n_nodes,
            pad_to_bucket=True,
            hessian_mode=hessian_mode,
            tol=1e-6,
        )

    def timings(p: Any, with_nll: bool) -> dict[str, float]:
        out: dict[str, float] = {}
        fns = [("value_and_grad", p.value_and_grad), ("hessian", p.hessian)]
        if with_nll:
            fns.insert(0, ("nll", p.nll))
        for name, fn in fns:
            began = time.perf_counter()
            jax.block_until_ready(fn(x))
            out[f"{name}_first_call_seconds"] = time.perf_counter() - began
            out[f"{name}_ms"] = _median_ms(lambda fn=fn: fn(x), repeats)
        return out

    report: dict[str, Any] = {
        "n_free": int(x.shape[0]),
        "n_nodes": base_nodes,
        "hessian_mode": base_mode,
        **timings(problem(base_nodes), True),
    }
    ll = {n: -float(problem(n).nll(x)) for n in {*_NODE_SWEEP, base_nodes}}
    sweep = []
    for n in _NODE_SWEEP:
        t = timings(problem(n), False)
        sweep.append(
            {
                "n_nodes": n,
                "log_likelihood": ll[n],
                "diff_from_case_nodes": ll[n] - ll[base_nodes],
                "value_and_grad_ms": t["value_and_grad_ms"],
                "hessian_ms": t["hessian_ms"],
            }
        )
    report["n_nodes_sweep"] = sweep
    reference = np.asarray(problem(base_nodes, "fwd-fwd").hessian(x))
    modes = []
    for mode in ("fwd-fwd", "fwd-rev", "fd-grad"):
        p = problem(base_nodes, mode)
        began = time.perf_counter()
        h = np.asarray(jax.block_until_ready(p.hessian(x)))
        first = time.perf_counter() - began
        modes.append(
            {
                "hessian_mode": mode,
                "first_call_seconds": first,
                "hessian_ms": _median_ms(lambda p=p: p.hessian(x), repeats),
                "max_abs_diff": float(np.max(np.abs(h - reference))),
                "max_abs": float(np.max(np.abs(reference))),
            }
        )
    report["hessian_modes"] = modes
    return report


def summary(report: dict[str, Any]) -> str:
    """Format a few lines for the terminal."""
    if "bench_case" in report:
        b = report["bench_case"]
        return (
            f"n_free {b['n_free']}; nll {b['nll_ms']:.1f} ms, "
            f"value_and_grad {b['value_and_grad_ms']:.1f} ms, "
            f"hessian {b['hessian_ms']:.1f} ms"
        )
    if "timing" not in report:
        e = report["evaluate"]
        text = f"log-likelihood at the warm start: {e['log_likelihood']!r}"
        if "stored_log_likelihood" in e:
            text += (
                f"; stored {e['stored_log_likelihood']!r}"
                f"; difference {e['difference']!r}"
            )
        return text
    t, c, k = report["timing"], report["counts"], report["compile"]
    return (
        f"total {t['total_seconds']:.2f} s; inner fits {c['inner_fits']} "
        f"({c['fit_at']} fit_at, {c['joint']} joint), profile calls "
        f"{c['profile_calls']} ({c['cache_hits']} cache hits); "
        f"compilations {k['count']} ({k['seconds']:.2f} s); "
        f"post-step runs {c['post_step_runs']} ({c['post_step_seconds']:.2f} s); "
        f"log-likelihood {report['result']['log_likelihood']:.4f}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--case", type=Path, help="a .pkl or .npz case file")
    src.add_argument("--synthetic", action="store_true", help="a small simulated case")
    p.add_argument("--kind", choices=KINDS, help="model family (default: the case's)")
    p.add_argument("--k", type=int, help="number of free knots (default: the case's)")
    p.add_argument("--max-sweeps", type=int, help="cap the Brent sweeps")
    p.add_argument(
        "--search-nodes",
        type=int,
        help="quadrature nodes of the search (0: the fit's n_nodes, no check); "
        "default: fit_knots' own",
    )
    p.add_argument(
        "--method",
        choices=("brent", "de-profile", "grid-newton", "default"),
        default="brent",
        help="run only this method; 'default' is fit_knots' own choice "
        "(grid-newton for several knots); default: brent",
    )
    p.add_argument(
        "--cold", action="store_true", help="a .pkl case: drop its warm starts"
    )
    p.add_argument("--evaluate-only", action="store_true", help="skip the search")
    p.add_argument(
        "--bench-only",
        action="store_true",
        help="a .pkl case: time nll, gradient, Hessian and an n_nodes sweep",
    )
    p.add_argument("--no-bench", action="store_true", help="skip the micro-benchmark")
    p.add_argument("--bench-repeats", type=int, default=5)
    p.add_argument("--cprofile", type=Path, help="write a .prof file here")
    p.add_argument("--jax-trace", type=Path, help="directory for jax.profiler.trace")
    p.add_argument("--save-case", type=Path, help="write the case as .npz and go on")
    p.add_argument(
        "--min-spacing",
        type=float,
        help="override the free knots' minimum spacing (pickled cases only)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True, help="JSON report path")
    return p.parse_args(argv)


def _no_search_report(
    args: argparse.Namespace, case: dict[str, Any], data: Any, model: Any
) -> dict[str, Any]:
    """Report of ``--bench-only`` or ``--evaluate-only`` (no search)."""
    if args.bench_only:
        if not case.get("pickle"):
            msg = "--bench-only needs a .pkl case"
            raise SystemExit(msg)
        return {"bench_case": bench_case(case, args.bench_repeats)}
    options = case.get("fit_kwargs", {}) if case.get("pickle") else None
    evaluate = evaluate_warm_start(
        data, model, case["warm_start"], case.get("constraints"), options
    )
    if case.get("stored_log_likelihood") is not None:
        stored = float(case["stored_log_likelihood"])
        evaluate["stored_log_likelihood"] = stored
        ll = evaluate["log_likelihood"]
        evaluate["difference"] = None if ll is None else ll - stored
    return {"evaluate": evaluate}


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run the profile and write the report."""
    args = parse_args(argv)
    if args.synthetic:
        case = synthetic_case(args.kind or "pchip", args.k or 2, args.seed)
    elif args.case.suffix == ".pkl":
        case = load_pickle_case(args.case)
    else:
        case = load_case(args.case)
    kind = args.kind or case["spec"]["kind"]
    k = args.k or case["spec"]["k"]
    if args.save_case and not case.get("pickle"):
        save_case(case, args.save_case)
    if case.get("pickle"):
        data, model = case_groups(case), case["model"]
        if args.min_spacing is not None:
            ranges = model.knots.ranges
            bounds = ranges[0] if len(set(ranges)) == 1 else ranges
            knots = dataclasses.replace(
                model.knots, bounds=bounds, min_spacing=args.min_spacing
            )
            model = dataclasses.replace(model, knots=knots)
    else:
        data = build_data(case)
        model = build_model(case["spec"], case["end_time"], kind, k)
    report: dict[str, Any] = {"case": {"kind": kind, "k": k}}
    if model.knots is not None:
        report["case"]["min_spacing"] = model.knots.min_spacing
    if case.get("pickle"):
        report["case"]["source"] = case.get("source")
    if args.bench_only or args.evaluate_only:
        report.update(_no_search_report(args, case, data, model))
    else:
        result, search = run_search(data, model, case, args)
        report.update(search)
        if not args.no_bench and not case.get("pickle"):
            report["bench"] = bench_evaluation(
                data, case, np.asarray(result.knot_times), args.bench_repeats
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(summary(report))  # command-line script
    return report


if __name__ == "__main__":
    main()
