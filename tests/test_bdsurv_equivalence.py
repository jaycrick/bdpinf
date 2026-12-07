"""Check every piece of maths implemented in both bdpinf (JAX) and bdsurv (NumPy).

Each row of ``ROWS`` pairs a bdpinf callable with its bdsurv twin, a hypothesis
strategy for the shared inputs and a tolerance.
One test is parametrised over the rows, so a failure names the pair and prints
the inputs of the worst mismatch.
New maths implemented in both packages needs a row here.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from bdsurv import (
    GompertzHazard,
    LogisticHazard,
    LogLogisticHazard,
    LomaxHazard,
    PiecewiseConstant,
    PiecewiseHazard,
    PiecewiseLinear,
    PowerHazard,
    SumHazard,
    log_survival_probability,
)
from bdsurv._hazard import cumulative as bdsurv_cumulative  # internal to bdsurv
from bdsurv._hazard import log_integral as bdsurv_log_integral  # internal to bdsurv
from bdsurv._hazard import value as bdsurv_value  # internal to bdsurv
from bdsurv.contour_conditioned import (
    _log_spine_weights,  # pyright: ignore[reportPrivateUsage]
)
from bdsurv.rates import as_rate, resolve_rates
from bdsurv.survival import log_extinction_odds
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from bdpinf.models import math_general as mg
from bdpinf.models import math_nested as mn
from bdpinf.models.disasters import (
    DeathWithDisasters,
    Disasters,
    log_survival_through,
)
from bdpinf.models.math_extinction import calculate_extinction_pr
from bdpinf.models.rate_functions import (
    LogisticRate,
    LogLogisticRate,
    LomaxRate,
    PiecewiseConstantRate,
    PiecewiseCubicRate,
    PiecewiseExponentialRate,
    PiecewiseLinearRate,
    PiecewiseQuadraticRate,
    PowerRate,
)
from bdpinf.simulation import to_bdsurv_rate

Case = dict[str, Any]
Strategy = st.SearchStrategy[Case]

# --------------------------------------------------------------------------
# Strategies
# --------------------------------------------------------------------------

_RATE = st.floats(0.0, 3.0)
_POSITIVE_RATE = st.floats(0.05, 3.0)
_WIDTH = st.floats(0.3, 3.0)
_FRACTION = st.floats(0.02, 0.98)


def _float_list(
    elements: st.SearchStrategy[float], n: int
) -> st.SearchStrategy[list[float]]:
    return st.lists(elements, min_size=n, max_size=n)


@st.composite
def _epochs(
    draw: st.DrawFn, *, linear: bool, positive: bool = False, max_epochs: int = 4
) -> Case:
    """Epoch ends and per-epoch rate values (start and end values if ``linear``)."""
    n = draw(st.integers(1, max_epochs))
    widths = draw(_float_list(_WIDTH, n))
    rate = _POSITIVE_RATE if positive else _RATE
    ends = np.cumsum(widths)
    starts = np.concatenate([[0.0], ends[:-1]])
    case: Case = {"ends": ends, "starts": starts, "n": n}
    case["v0"] = np.array(draw(_float_list(rate, n)))
    case["v1"] = np.array(draw(_float_list(rate, n))) if linear else case["v0"]
    return case


@st.composite
def _linear_with_interior_times(draw: st.DrawFn) -> Case:
    case = draw(_epochs(linear=True))
    fractions = np.array(draw(_float_list(_FRACTION, case["n"])))
    case["t"] = case["starts"] + fractions * (case["ends"] - case["starts"])
    return case


@st.composite
def _constant_with_interior_times(draw: st.DrawFn) -> Case:
    case = draw(_epochs(linear=False))
    fractions = np.array(draw(_float_list(_FRACTION, case["n"])))
    case["t"] = case["starts"] + fractions * (case["ends"] - case["starts"])
    return case


@st.composite
def _linear_with_any_times(draw: st.DrawFn) -> Case:
    """Linear rates and times anywhere in ``[0, T]``, edges included."""
    case = draw(_epochs(linear=True))
    fractions = np.array(draw(_float_list(st.floats(0.0, 1.0), case["n"])))
    interior = case["starts"] + fractions * (case["ends"] - case["starts"])
    case["t"] = np.concatenate([interior, case["ends"]])
    return case


_SURVIVAL_EDGE_CASES = [
    (0.1, 1.0, 5.0),
    (0.9, 1.0, 50.0),
    (1.0, 2.0, 20.0),
    (1.0, 10.0, 100.0),  # deep subcritical: 1 - P0 is tiny
    (2.0, 0.5, 3.0),  # supercritical
    (0.05, 1.0, 0.1),  # short horizon
]


def _as_case(birth: float, death: float, time: float) -> Case:
    return {"birth": birth, "death": death, "time": time}


def _constant_rate_cases() -> Strategy:
    """Constant rates well away from the critical case ``birth == death``."""
    random = st.builds(
        _as_case, st.floats(0.01, 5.0), st.floats(0.01, 5.0), st.floats(0.1, 100.0)
    ).filter(lambda c: abs(c["birth"] - c["death"]) > 0.01 * c["death"])
    return st.one_of(
        random, st.sampled_from(_SURVIVAL_EDGE_CASES).map(lambda c: _as_case(*c))
    )


def _near_critical_cases() -> Strategy:
    """Constant rates with ``birth`` within 1e-3 (relative) of ``death``, or equal."""
    ratio = st.one_of(st.just(0.0), st.floats(1e-9, 1e-3), st.floats(-1e-3, -1e-9))
    return st.builds(
        lambda death, delta, time: _as_case(death * (1.0 + delta), death, time),
        st.floats(0.05, 3.0),
        ratio,
        st.floats(0.1, 60.0),
    )


@st.composite
def _disasters(draw: st.DrawFn, ends: np.ndarray) -> Disasters:
    """One to three disasters strictly inside ``(0, T)``, off the epoch ends."""
    horizon = float(ends[-1])
    count = draw(st.integers(1, 3))
    fractions = sorted(set(draw(_float_list(st.floats(0.05, 0.95), count))))
    times = [f * horizon for f in fractions]
    assume(all(abs(t - e) > 1e-6 for t in times for e in ends))
    assume(all(b - a > 1e-6 for a, b in pairwise(times)))
    probs = draw(_float_list(st.floats(0.05, 0.9), len(times)))
    return Disasters.at(times, probs)


@st.composite
def _rates_with_disasters(draw: st.DrawFn, *, linear: bool) -> Case:
    case = draw(_epochs(linear=linear, positive=True))
    case["w0"] = np.array(draw(_float_list(_POSITIVE_RATE, case["n"])))
    case["w1"] = (
        np.array(draw(_float_list(_POSITIVE_RATE, case["n"]))) if linear else case["w0"]
    )
    case["disasters"] = draw(_disasters(case["ends"]))
    return case


@st.composite
def _rates_disasters_and_times(draw: st.DrawFn, *, linear: bool) -> Case:
    case = draw(_rates_with_disasters(linear=linear))
    horizon = float(case["ends"][-1])
    fractions = draw(_float_list(st.floats(0.02, 0.98), 3))
    times = np.array([f * horizon for f in fractions])
    avoid = np.array(case["disasters"].times)
    assume(bool(np.all(np.abs(times[:, None] - avoid[None, :]) > 1e-6)))
    case["t"] = times
    return case


@st.composite
def _spine_cases(draw: st.DrawFn, *, linear: bool) -> Case:
    case = draw(_rates_with_disasters(linear=linear))
    horizon = float(case["ends"][-1])
    ages = np.array(draw(_float_list(st.floats(0.02, 0.98), 4))) * horizon
    # bdsurv takes I at a disaster time as the right limit, bdpinf as the left
    # (issue #14), so the level T - age stays off the disaster times.
    levels = horizon - ages
    avoid = np.array(case["disasters"].times)
    assume(bool(np.all(np.abs(levels[:, None] - avoid[None, :]) > 1e-6)))
    case["ages"] = ages
    return case


@st.composite
def _disaster_log_sum_cases(draw: st.DrawFn) -> Case:
    times = draw(
        st.lists(st.floats(0.5, 20.0), min_size=1, max_size=5, unique=True).map(sorted)
    )
    assume(all(b - a > 1e-6 for a, b in pairwise(times)))
    probs = draw(_float_list(st.floats(0.0, 0.95), len(times)))
    # Interval edges drawn from the disaster times as well, to hit (s, e].
    point = st.one_of(st.floats(0.0, 25.0), st.sampled_from(times))
    s = np.array(draw(_float_list(point, 4)))
    e = np.array(draw(_float_list(point, 4)))
    return {"disasters": Disasters.at(times, probs), "s": s, "e": e}


@st.composite
def _logistic_cases(draw: st.DrawFn) -> Case:
    sign = draw(st.sampled_from([-1.0, 1.0]))
    horizon = draw(st.floats(1.0, 10.0))
    return {
        "L": draw(st.floats(0.05, 3.0)),
        "k": sign * draw(st.floats(0.05, 6.0)),
        "c": draw(st.floats(-2.0, 12.0)),
        "floor": draw(st.sampled_from([0.0, 0.05, 0.4])),
        "horizon": horizon,
        "t": np.array(draw(_float_list(st.floats(0.0, 1.0), 5))) * horizon,
    }


@st.composite
def _power_cases(draw: st.DrawFn) -> Case:
    return {
        "c": draw(st.floats(0.05, 3.0)),
        "p": draw(st.floats(-0.9, 3.0)),
        "t": np.array(draw(_float_list(st.floats(0.01, 8.0), 5))),
    }


@st.composite
def _shape_scale_cases(draw: st.DrawFn) -> Case:
    return {
        "shape": draw(st.floats(0.3, 4.0)),
        "scale": draw(st.floats(0.3, 6.0)),
        "t": np.array(draw(_float_list(st.floats(0.01, 8.0), 5))),
    }


@st.composite
def _spline_cases(draw: st.DrawFn) -> Case:
    n = draw(st.integers(1, 4))
    ends = np.cumsum(draw(_float_list(_WIDTH, n)))
    knots = np.array(draw(_float_list(st.floats(0.05, 1.5), n + 1)))
    fractions = np.array(draw(_float_list(_FRACTION, n)))
    starts = np.concatenate([[0.0], ends[:-1]])
    return {
        "ends": ends,
        "knots": knots,
        "slope": draw(st.floats(-0.3, 0.3)),
        "t": starts + fractions * (ends - starts),
    }


# --------------------------------------------------------------------------
# bdpinf and bdsurv sides, by row
# --------------------------------------------------------------------------


def _pl_rate(case: Case) -> PiecewiseLinearRate:
    return PiecewiseLinearRate(
        jnp.asarray(case["v0"]), jnp.asarray(case["v1"]), jnp.asarray(case["ends"])
    )


def _pl_rate_from(case: Case, v0: str, v1: str) -> PiecewiseLinearRate:
    return PiecewiseLinearRate(
        jnp.asarray(case[v0]), jnp.asarray(case[v1]), jnp.asarray(case["ends"])
    )


def _sv_linear(case: Case, v0: str = "v0", v1: str = "v1") -> Any:
    return as_rate(PiecewiseLinear(case[v0], case[v1], case["ends"]))


def _pc_pair(case: Case) -> tuple[PiecewiseConstantRate, PiecewiseConstantRate]:
    ends = jnp.asarray(case["ends"])
    return (
        PiecewiseConstantRate(jnp.asarray(case["v0"]), ends),
        PiecewiseConstantRate(jnp.asarray(case["w0"]), ends),
    )


def _sv_pair(case: Case, *, linear: bool) -> tuple[Any, Any]:
    if linear:
        return _sv_linear(case, "v0", "v1"), _sv_linear(case, "w0", "w1")
    return (
        as_rate(PiecewiseConstant(case["v0"], case["ends"])),
        as_rate(PiecewiseConstant(case["w0"], case["ends"])),
    )


def _rate_pair(case: Case, *, linear: bool) -> tuple[Any, Any]:
    """Return the bdpinf birth and death rates of a ``_rates_with_disasters`` case."""
    if linear:
        return _pl_rate_from(case, "v0", "v1"), _pl_rate_from(case, "w0", "w1")
    return _pc_pair(case)


def _pl_value_pinf(case: Case) -> np.ndarray:
    return np.asarray(_pl_rate(case)(jnp.asarray(case["t"])))


def _pl_value_sv(case: Case) -> np.ndarray:
    return np.asarray(bdsurv_value(_sv_linear(case), case["t"]))


def _pl_cumulative_pinf(case: Case) -> np.ndarray:
    t = jnp.asarray(case["t"])
    return np.asarray(_pl_rate(case).integral(jnp.zeros_like(t), t))


def _pl_cumulative_sv(case: Case) -> np.ndarray:
    return np.asarray(bdsurv_cumulative(_sv_linear(case), case["t"]))


def _pc_value_pinf(case: Case) -> np.ndarray:
    rate = PiecewiseConstantRate(jnp.asarray(case["v0"]), jnp.asarray(case["ends"]))
    return np.asarray(rate(jnp.asarray(case["t"])))


def _pc_value_sv(case: Case) -> np.ndarray:
    rate = as_rate(PiecewiseConstant(case["v0"], case["ends"]))
    return np.asarray(bdsurv_value(rate, case["t"]))


def _pc_cumulative_pinf(case: Case) -> np.ndarray:
    rate = PiecewiseConstantRate(jnp.asarray(case["v0"]), jnp.asarray(case["ends"]))
    t = jnp.asarray(case["t"])
    return np.asarray(rate.integral(jnp.zeros_like(t), t))


def _pc_cumulative_sv(case: Case) -> np.ndarray:
    rate = as_rate(PiecewiseConstant(case["v0"], case["ends"]))
    return np.asarray(bdsurv_cumulative(rate, case["t"]))


def _extinction_pinf(case: Case) -> np.ndarray:
    return np.asarray(
        calculate_extinction_pr(
            jnp.array([case["birth"]]),
            jnp.array([case["death"]]),
            jnp.array([case["time"]]),
        )
    )


def _extinction_sv(case: Case) -> np.ndarray:
    return np.asarray(
        -math.expm1(
            log_survival_probability(case["birth"], case["death"], case["time"])
        )
    )


def _log_survival_pinf(case: Case) -> np.ndarray:
    log_i = mn.nested_terms(
        jnp.array([case["birth"]]),
        jnp.array([case["death"]]),
        jnp.array([case["time"]]),
    ).log_i_total
    return np.asarray(-np.logaddexp(0.0, float(log_i)))


def _log_survival_sv(case: Case) -> np.ndarray:
    return np.asarray(
        log_survival_probability(case["birth"], case["death"], case["time"])
    )


def _extinction_disasters_pinf(case: Case) -> np.ndarray:
    birth, death = _pc_pair(case)
    return np.asarray(
        calculate_extinction_pr(
            birth.values,
            death.values,
            birth.epoch_end_times,
            disasters=case["disasters"],
        )
    )


def _extinction_disasters_sv(case: Case) -> np.ndarray:
    log_s = log_survival_probability(
        PiecewiseConstant(case["v0"], case["ends"]),
        PiecewiseConstant(case["w0"], case["ends"]),
        float(case["ends"][-1]),
        disasters=case["disasters"],
    )
    return np.asarray(-math.expm1(log_s))


def _log_integral_pinf(case: Case, *, weight: str) -> np.ndarray:
    birth, death = _rate_pair(case, linear=True)
    terms = mg.general_terms(birth, death)
    return np.asarray(terms.log_i_total if weight == "death" else terms.log_l_total)


def _log_integral_sv(case: Case, *, weight: str) -> np.ndarray:
    birth, death = _sv_pair(case, linear=True)
    chosen = death if weight == "death" else birth
    return np.asarray(
        bdsurv_log_integral(chosen, birth, death, float(case["ends"][-1]), sign=-1.0)
    )


def _log_one_plus_i_pinf(case: Case, *, linear: bool) -> np.ndarray:
    """``ln(1 + I(t))`` from ``ln W(t) = Gamma(t) + ln(1 + I(t))`` in bdpinf."""
    birth, death = _rate_pair(case, linear=linear)
    terms = mg.terms_for(birth, death, disasters=case["disasters"])
    t = jnp.asarray(case["t"])
    wrapped = DeathWithDisasters(death, case["disasters"])
    gamma = birth.integral(jnp.zeros_like(t), t) - wrapped.integral(
        jnp.zeros_like(t), t
    )
    return np.asarray(mg.log_nested_w(terms, t) - gamma)


def _log_one_plus_i_sv(case: Case, *, linear: bool) -> np.ndarray:
    birth, death = _sv_pair(case, linear=linear)
    return np.array(
        [
            np.logaddexp(0.0, log_extinction_odds(birth, death, t, case["disasters"]))
            for t in case["t"]
        ]
    )


def _disaster_sum_pinf(case: Case) -> np.ndarray:
    return np.asarray(
        log_survival_through(
            case["disasters"], jnp.asarray(case["s"]), jnp.asarray(case["e"])
        )
    )


def _disaster_sum_sv(case: Case) -> np.ndarray:
    disasters: Disasters = case["disasters"]
    return np.array(
        [
            disasters.log_survival_between(float(s), float(e))
            for s, e in zip(case["s"], case["e"], strict=True)
        ]
    )


def _spine_pinf(case: Case, *, linear: bool) -> np.ndarray:
    birth, death = _rate_pair(case, linear=linear)
    terms = mg.terms_for(birth, death, disasters=case["disasters"])
    ages = jnp.asarray(case["ages"])
    _, log_ratio = mg.non_spine_log_density_and_spine_ratio(terms, ages)
    return np.asarray(log_ratio)


def _spine_sv(case: Case, *, linear: bool) -> np.ndarray:
    ends = case["ends"]
    horizon = float(ends[-1])
    if linear:
        birth_in = PiecewiseLinear(case["v0"], case["v1"], ends)
        death_in = PiecewiseLinear(case["w0"], case["w1"], ends)
    else:
        birth_in = PiecewiseConstant(case["v0"], ends)
        death_in = PiecewiseConstant(case["w0"], ends)
    birth, death, end = resolve_rates(birth_in, death_in, horizon)
    return _log_spine_weights(birth, death, end, list(case["ages"]), case["disasters"])


def _logistic_pinf(case: Case, *, cumulative: bool) -> np.ndarray:
    rate = LogisticRate(
        case["L"], case["k"], case["c"], end_time=case["horizon"], floor=case["floor"]
    )
    t = jnp.asarray(case["t"])
    return np.asarray(rate.integral(jnp.zeros_like(t), t) if cumulative else rate(t))


def _logistic_sv(case: Case, *, cumulative: bool) -> np.ndarray:
    hazard = SumHazard.with_floor(
        case["floor"], LogisticHazard(case["L"], case["k"], case["c"])
    )
    return np.asarray(
        hazard.cumulative_hazard(case["t"]) if cumulative else hazard.hazard(case["t"])
    )


def _power_pinf(case: Case, *, cumulative: bool) -> np.ndarray:
    rate = PowerRate(case["c"], case["p"], end_time=10.0)
    t = jnp.asarray(case["t"])
    return np.asarray(rate.integral(jnp.zeros_like(t), t) if cumulative else rate(t))


def _power_sv(case: Case, *, cumulative: bool) -> np.ndarray:
    hazard = PowerHazard(case["c"], case["p"])
    return np.asarray(
        hazard.cumulative_hazard(case["t"]) if cumulative else hazard.hazard(case["t"])
    )


_SHAPE_SCALE: dict[str, tuple[Any, Any]] = {
    "loglogistic": (LogLogisticRate, LogLogisticHazard),
    "lomax": (LomaxRate, LomaxHazard),
}


def _shape_scale_pinf(case: Case, *, family: str, cumulative: bool) -> np.ndarray:
    rate = _SHAPE_SCALE[family][0](case["shape"], case["scale"], end_time=10.0)
    t = jnp.asarray(case["t"])
    return np.asarray(rate.integral(jnp.zeros_like(t), t) if cumulative else rate(t))


def _shape_scale_sv(case: Case, *, family: str, cumulative: bool) -> np.ndarray:
    hazard = _SHAPE_SCALE[family][1](case["shape"], case["scale"])
    return np.asarray(
        hazard.cumulative_hazard(case["t"]) if cumulative else hazard.hazard(case["t"])
    )


def _spline_rate(case: Case, kind: str) -> PiecewiseQuadraticRate | PiecewiseCubicRate:
    knots, ends = jnp.asarray(case["knots"]), jnp.asarray(case["ends"])
    if kind == "quadratic":
        return PiecewiseQuadraticRate.spline(knots, case["slope"], ends)
    if kind == "cubic_natural":
        return PiecewiseCubicRate.natural_spline(knots, ends)
    return PiecewiseCubicRate.pchip(knots, ends)


def _spline_pinf(case: Case, *, kind: str, cumulative: bool) -> np.ndarray:
    rate = _spline_rate(case, kind)
    t = jnp.asarray(case["t"])
    return np.asarray(rate.integral(jnp.zeros_like(t), t) if cumulative else rate(t))


def _spline_sv(case: Case, *, kind: str, cumulative: bool) -> np.ndarray:
    rate = _spline_rate(case, kind)
    grid = jnp.linspace(0.0, float(case["ends"][-1]), 400)
    assume(float(jnp.min(rate(grid))) > 1e-6)  # bdsurv rejects negative rates
    hazard: Any = to_bdsurv_rate(rate)
    return np.asarray(
        hazard.cumulative_hazard(case["t"]) if cumulative else hazard.hazard(case["t"])
    )


@st.composite
def _exponential_cases(draw: st.DrawFn) -> Case:
    case = draw(_epochs(linear=True, positive=True))
    fractions = np.array(draw(_float_list(_FRACTION, case["n"])))
    case["t"] = case["starts"] + fractions * (case["ends"] - case["starts"])
    return case


def _exponential_pinf(case: Case, *, cumulative: bool) -> np.ndarray:
    rate = PiecewiseExponentialRate(
        jnp.asarray(case["v0"]), jnp.asarray(case["v1"]), jnp.asarray(case["ends"])
    )
    t = jnp.asarray(case["t"])
    return np.asarray(rate.integral(jnp.zeros_like(t), t) if cumulative else rate(t))


def _exponential_sv(case: Case, *, cumulative: bool) -> np.ndarray:
    widths = case["ends"] - case["starts"]
    growth = np.log(case["v1"] / case["v0"]) / widths
    hazard = PiecewiseHazard(
        [GompertzHazard(a, b) for a, b in zip(case["v0"], growth, strict=True)],
        case["ends"],
    )
    return np.asarray(
        hazard.cumulative_hazard(case["t"]) if cumulative else hazard.hazard(case["t"])
    )


@st.composite
def _gompertz_cases(draw: st.DrawFn) -> Case:
    return {
        "a": draw(st.floats(0.05, 3.0)),
        "b": draw(st.floats(-1.5, 1.5)),
        "horizon": 10.0,
        "t": np.array(draw(_float_list(st.floats(0.0, 10.0), 5))),
    }


def _gompertz_pinf(case: Case, *, cumulative: bool) -> np.ndarray:
    rate = PiecewiseExponentialRate.gompertz(case["a"], case["b"], case["horizon"])
    t = jnp.asarray(case["t"])
    return np.asarray(rate.integral(jnp.zeros_like(t), t) if cumulative else rate(t))


def _gompertz_sv(case: Case, *, cumulative: bool) -> np.ndarray:
    hazard = GompertzHazard(case["a"], case["b"])
    return np.asarray(
        hazard.cumulative_hazard(case["t"]) if cumulative else hazard.hazard(case["t"])
    )


# --------------------------------------------------------------------------
# The table
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """A bdpinf callable, its bdsurv twin, their inputs and the tolerance."""

    name: str
    bdpinf: Callable[[Case], np.ndarray]
    bdsurv: Callable[[Case], np.ndarray]
    inputs: Strategy
    rtol: float
    atol: float
    examples: int = 20
    proportional: bool = False
    """Compare up to an additive constant (``-inf`` entries must agree)."""


def _paired(
    pinf: Callable[..., np.ndarray], sv: Callable[..., np.ndarray], **kwargs: Any
) -> tuple[Callable[[Case], np.ndarray], Callable[[Case], np.ndarray]]:
    """Bind keyword arguments to a bdpinf/bdsurv pair, keeping the function names."""

    def bound_pinf(case: Case) -> np.ndarray:
        return pinf(case, **kwargs)

    def bound_sv(case: Case) -> np.ndarray:
        return sv(case, **kwargs)

    bound_pinf.__name__, bound_sv.__name__ = pinf.__name__, sv.__name__
    return bound_pinf, bound_sv


def _parametric_rows() -> list[Row]:
    rows: list[Row] = []
    for cumulative in (False, True):
        label = "cumulative" if cumulative else "value"
        tol = {"rtol": 1e-9, "atol": 1e-12}
        pinf, sv = _paired(_logistic_pinf, _logistic_sv, cumulative=cumulative)
        rows.append(Row(f"logistic_{label}", pinf, sv, _logistic_cases(), **tol))
        pinf, sv = _paired(_power_pinf, _power_sv, cumulative=cumulative)
        rows.append(Row(f"power_{label}", pinf, sv, _power_cases(), **tol))
        for family in _SHAPE_SCALE:
            pinf, sv = _paired(
                _shape_scale_pinf, _shape_scale_sv, family=family, cumulative=cumulative
            )
            rows.append(Row(f"{family}_{label}", pinf, sv, _shape_scale_cases(), **tol))
        pinf, sv = _paired(_gompertz_pinf, _gompertz_sv, cumulative=cumulative)
        rows.append(Row(f"gompertz_{label}", pinf, sv, _gompertz_cases(), **tol))
        pinf, sv = _paired(_exponential_pinf, _exponential_sv, cumulative=cumulative)
        rows.append(
            Row(f"piecewise_exponential_{label}", pinf, sv, _exponential_cases(), **tol)
        )
        for kind in ("quadratic", "cubic_natural", "cubic_pchip"):
            pinf, sv = _paired(
                _spline_pinf, _spline_sv, kind=kind, cumulative=cumulative
            )
            rows.append(
                Row(
                    f"spline_{kind}_{label}",
                    pinf,
                    sv,
                    _spline_cases(),
                    rtol=1e-9,
                    atol=1e-11,
                    examples=15,
                )
            )
    return rows


def _build_rows() -> list[Row]:
    rows = [
        Row(
            "piecewise_linear_value",
            _pl_value_pinf,
            _pl_value_sv,
            _linear_with_interior_times(),
            rtol=1e-12,
            atol=1e-12,
        ),
        Row(
            "piecewise_linear_cumulative",
            _pl_cumulative_pinf,
            _pl_cumulative_sv,
            _linear_with_any_times(),
            rtol=1e-11,
            atol=1e-12,
        ),
        Row(
            "piecewise_constant_value",
            _pc_value_pinf,
            _pc_value_sv,
            _constant_with_interior_times(),
            rtol=1e-13,
            atol=0.0,
        ),
        Row(
            "piecewise_constant_cumulative",
            _pc_cumulative_pinf,
            _pc_cumulative_sv,
            _constant_with_interior_times(),
            rtol=1e-11,
            atol=1e-12,
        ),
        Row(
            "constant_rate_extinction_probability",
            _extinction_pinf,
            _extinction_sv,
            _constant_rate_cases(),
            rtol=1e-9,
            atol=1e-12,
        ),
        # Near criticality both closed forms divide small differences
        # (birth - death), losing digits differently, so this row gets a margin of one digit.
        Row(
            "constant_rate_extinction_probability_near_critical",
            _extinction_pinf,
            _extinction_sv,
            _near_critical_cases(),
            rtol=1e-8,
            atol=1e-10,
            examples=40,
        ),
        Row(
            "constant_rate_log_survival",
            _log_survival_pinf,
            _log_survival_sv,
            st.one_of(_constant_rate_cases(), _near_critical_cases()),
            rtol=1e-8,
            atol=1e-9,
        ),
        Row(
            "extinction_probability_with_disasters",
            _extinction_disasters_pinf,
            _extinction_disasters_sv,
            _rates_with_disasters(linear=False),
            rtol=1e-9,
            atol=1e-12,
            examples=10,
        ),
        Row(
            "log_integral_mu_weight",
            *_paired(_log_integral_pinf, _log_integral_sv, weight="death"),
            _epochs_with_death(),
            rtol=1e-8,
            atol=1e-9,
        ),
        Row(
            "log_integral_lambda_weight",
            *_paired(_log_integral_pinf, _log_integral_sv, weight="birth"),
            _epochs_with_death(),
            rtol=1e-8,
            atol=1e-9,
        ),
        Row(
            "log_one_plus_i_with_disasters_constant",
            *_paired(_log_one_plus_i_pinf, _log_one_plus_i_sv, linear=False),
            _rates_disasters_and_times(linear=False),
            rtol=1e-8,
            atol=1e-9,
        ),
        Row(
            "log_one_plus_i_with_disasters_linear",
            *_paired(_log_one_plus_i_pinf, _log_one_plus_i_sv, linear=True),
            _rates_disasters_and_times(linear=True),
            rtol=1e-8,
            atol=1e-9,
            examples=8,
        ),
        Row(
            "disaster_log_survival_sum",
            _disaster_sum_pinf,
            _disaster_sum_sv,
            _disaster_log_sum_cases(),
            rtol=1e-13,
            atol=1e-13,
        ),
        Row(
            "spine_weights_constant",
            *_paired(_spine_pinf, _spine_sv, linear=False),
            _spine_cases(linear=False),
            rtol=1e-8,
            atol=1e-8,
            proportional=True,
        ),
        Row(
            "spine_weights_linear",
            *_paired(_spine_pinf, _spine_sv, linear=True),
            _spine_cases(linear=True),
            rtol=1e-8,
            atol=1e-8,
            examples=10,
            proportional=True,
        ),
        *_parametric_rows(),
    ]
    names = [row.name for row in rows]
    assert len(names) == len(set(names))
    return rows


@st.composite
def _epochs_with_death(draw: st.DrawFn) -> Case:
    """Linear birth and death rates on shared epochs; the death rate is positive."""
    case = draw(_epochs(linear=True, positive=True))
    case["w0"] = np.array(draw(_float_list(_POSITIVE_RATE, case["n"])))
    case["w1"] = np.array(draw(_float_list(_POSITIVE_RATE, case["n"])))
    return case


ROWS = _build_rows()


def _describe(case: Case) -> str:
    return ", ".join(f"{key}={value!r}" for key, value in case.items())


class TestBdsurvEquivalence:
    """Test bdpinf maths against its bdsurv twin, row by row."""

    @pytest.mark.parametrize("row", ROWS, ids=lambda row: row.name)
    def test_bdpinf_matches_bdsurv(self, row: Row) -> None:
        @settings(
            max_examples=row.examples,
            derandomize=True,
            database=None,
            deadline=None,
            print_blob=False,
        )
        @given(case=row.inputs)
        def check(case: Case) -> None:
            """Compare the two sides on one drawn case."""
            actual = np.atleast_1d(row.bdpinf(case)).astype(float)
            expected = np.atleast_1d(row.bdsurv(case)).astype(float)
            if row.proportional:
                finite = np.isfinite(actual) & np.isfinite(expected)
                np.testing.assert_array_equal(
                    np.isneginf(actual),
                    np.isneginf(expected),
                    err_msg=f"{row.name}: -inf entries differ; inputs: {_describe(case)}",
                )
                assume(int(finite.sum()) >= 2)
                actual, expected = actual[finite], expected[finite]
                actual = actual - actual[0]
                expected = expected - expected[0]
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=row.rtol,
                atol=row.atol,
                err_msg=(
                    f"{row.name}: bdpinf {row.bdpinf.__name__} vs bdsurv "
                    f"{row.bdsurv.__name__} disagree; inputs: {_describe(case)}"
                ),
            )

        check()

    def test_disaster_time_limit_convention(self) -> None:
        r"""Exactly at a disaster time bdpinf takes the left limit of I, bdsurv the right.

        $I(t) = \int_0^t \mu e^{-\Gamma}$ plus an atom $(p_d/\theta_d) e^{-\Gamma(t_d^-)}$
        for each disaster $t_d \le t$, so $I$ jumps up at $t_d$.
        bdsurv includes the atom at $t = t_d$ (right limit); bdpinf evaluates every
        age-dependent quantity, $\mathcal W = e^{\Gamma}(1 + I)$ among them, just
        before the disaster (left limit), which keeps the age CDFs continuous when a
        date-range edge falls exactly on a disaster age.
        The two agree everywhere else, which the equivalence rows check.
        See https://github.com/jaycrick/bdpinf/issues/14.
        """
        t_d, p, shift = 2.0, 0.4, 1e-9
        ends = np.array([3.0, 6.0])
        birth_values, death_values = np.array([1.0, 1.3]), np.array([0.5, 0.4])
        disasters = Disasters.at(t_d, p)
        birth = PiecewiseConstantRate(jnp.asarray(birth_values), jnp.asarray(ends))
        death = PiecewiseConstantRate(jnp.asarray(death_values), jnp.asarray(ends))
        terms = mg.terms_for(birth, death, disasters=disasters, method="quadrature")
        sv_birth = as_rate(PiecewiseConstant(birth_values, ends))
        sv_death = as_rate(PiecewiseConstant(death_values, ends))

        def sv_log_i(t: float) -> float:
            return log_extinction_odds(sv_birth, sv_death, t, disasters)

        def pinf_log_one_plus_i(t: float) -> float:
            """``ln(1 + I(t))`` as ``ln W(t) - Gamma``, with ``Gamma`` before the atom."""
            start = jnp.zeros(1)
            gamma = float(
                birth.integral(start, jnp.array([t]))[0]
                - death.integral(start, jnp.array([t]))[0]
            ) + math.log1p(-p) * (t > t_d)
            return float(mg.log_nested_w(terms, jnp.array([t]))[0]) - gamma

        # bdsurv: right limit, the jump is the atom (p / theta) e^{-Gamma(t_d^-)}.
        gamma_before = float(
            birth.integral(jnp.zeros(1), jnp.array([t_d]))[0]
            - death.integral(jnp.zeros(1), jnp.array([t_d]))[0]
        )
        atom = p / (1.0 - p) * math.exp(-gamma_before)
        i_left, i_at, i_right = (
            math.exp(sv_log_i(t_d - shift)),
            math.exp(sv_log_i(t_d)),
            math.exp(sv_log_i(t_d + shift)),
        )
        assert i_at == pytest.approx(i_right, abs=1e-7)
        assert i_at == pytest.approx(i_left + atom, rel=1e-7)
        assert atom > 1e-3

        # bdpinf: left limit, so 1 + I(t_d) is the value just before the disaster.
        at = pinf_log_one_plus_i(t_d)
        assert at == pytest.approx(pinf_log_one_plus_i(t_d - shift), abs=1e-7)
        assert math.exp(at) == pytest.approx(1.0 + i_left, rel=1e-7)
        assert math.exp(at) != pytest.approx(1.0 + i_at, rel=1e-4)
