"""Test the natural-rate finish of stalled pchip fits and the pchip kink rows."""

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.optimize

from bdpinf.inference import fitting, pchip_finish
from bdpinf.inference.constraints import Constraints
from bdpinf.inference.fitting import FitResult, fit
from bdpinf.inference.likelihood import AgeData
from bdpinf.inference.pchip_finish import FINISH_TEST, FinishOutcome
from bdpinf.inference.rate_models import BirthDeathModel, FreeKnots
from bdpinf.models import rate_functions
from bdpinf.models.rate_functions import (
    PiecewiseCubicRate,
    PiecewiseLinearRate,
    pchip_kink_rows,
)
from bdpinf.simulation.age_sampling import simulate_ages_from_rates

_T = 1200.0
_EPOCHS = [400.0, 800.0, _T]
_NODES = 8
_MODEL = BirthDeathModel.spline(_EPOCHS, "pchip", "linear")
_FLAT = Constraints(equal=[_MODEL.death_names])
_FALLING = [0.006, 0.004, 0.0015, 0.0]
_GRID = np.array([0.0, 1.0, 2.0, 3.0])


def _data(seed: int, values: list[float]) -> AgeData:
    """Fifteen groups from a pchip birth rate."""
    times = jnp.array(_EPOCHS)
    birth = PiecewiseCubicRate.pchip(jnp.array(values), times)
    death = PiecewiseLinearRate.continuous(jnp.full(4, 0.002), times)
    rng = np.random.default_rng(seed)
    groups = [simulate_ages_from_rates(birth, death, rng) for _ in range(15)]
    return AgeData.from_groups(
        [np.asarray(g.non_spine_ages) for g in groups],
        _T,
        spine_ages=[float(g.spine_age) for g in groups],
    )


def _problem(data: AgeData) -> fitting._Problem:
    return fitting._prepare_problem(
        [data],
        _MODEL,
        _FLAT.compile(_MODEL.params),
        condition_on_survival=True,
        n_nodes=_NODES,
        pad_to_bucket=True,
        hessian_mode="fwd-rev",
        tol=1e-6,
    )


def _fit(data: AgeData, **kwargs: Any) -> FitResult:
    return fit(
        data,
        _MODEL,
        constraints=_FLAT,
        n_nodes=_NODES,
        compute_covariance=False,
        **kwargs,
    )


def _best_nearby(
    problem: fitting._Problem,
    build: Callable[[np.ndarray], np.ndarray],
    v0: np.ndarray,
) -> float:
    """Best log-likelihood that Nelder-Mead finds from ``v0`` (derivative free)."""

    def nll(v: np.ndarray) -> float:
        if np.any(v <= 0):
            return 1e20
        x = problem.compiled.reduce(jnp.asarray(build(v)))
        return float(problem.nll(x))

    result = scipy.optimize.minimize(
        nll,
        v0,
        method="Nelder-Mead",
        options={"xatol": 1e-12, "fatol": 1e-10, "maxiter": 4000, "maxfev": 4000},
    )
    return -float(result.fun)


@pytest.fixture(scope="module")
def tie() -> tuple[AgeData, FitResult]:
    """Fit data whose optimum is on a tie of two birth values."""
    data = _data(7, _FALLING)
    return data, _fit(data)


@pytest.fixture(scope="module")
def bound() -> tuple[AgeData, FitResult]:
    """Fit data whose optimum has an end-slope kink and two birth values at zero."""
    data = _data(3, _FALLING)
    return data, _fit(data)


class TestKinkRows:
    """Test the linear equations of the pchip branch conditions."""

    @staticmethod
    def _labels(values: list[float]) -> list[str]:
        rows = pchip_kink_rows(values, _GRID)
        for _, row in rows:
            assert row @ np.asarray(values) == pytest.approx(0.0, abs=1e-9)
        return [label for label, _ in rows]

    @staticmethod
    def _slopes(values: list[float]) -> np.ndarray:
        v = jnp.asarray(values, dtype=jnp.float64)
        return np.asarray(rate_functions._pchip_slopes(v, jnp.asarray(_GRID[1:])))

    def test_smooth_values_have_no_kink(self) -> None:
        assert self._labels([1.0, 2.0, 2.5, 4.0]) == []

    def test_tie_is_a_branch_of_the_inner_slope(self) -> None:
        assert self._labels([1.0, 3.0, 3.0, 2.0]) == ["tie 1"]
        up = self._slopes([1.0, 3.0, 3.0 + 1e-6, 2.0])[1]
        down = self._slopes([1.0, 3.0, 3.0 - 1e-6, 2.0])[1]
        assert min(up, down) == 0.0 < max(up, down)

    def test_end_slope_zero(self) -> None:
        values = [0.0, 1.0, 4.0, 5.0]  # d1 = 3 d0, so s = 0
        assert "end slope zero first" in self._labels(values)
        flat = self._slopes([0.0, 1.0, 4.0 - 1e-6, 5.0])[0]
        live = self._slopes([0.0, 1.0, 4.0 + 1e-6, 5.0])[0]
        assert min(flat, live) == 0.0

    def test_end_slope_three_secants(self) -> None:
        values = [0.0, 1.0, -2.0, 0.0]  # d1 = -3 d0, so s = 3 d0
        assert "end slope 3 secant first" in self._labels(values)
        eps = 1e-6
        clipped = self._slopes([0.0, 1.0, -2.0 - eps, 0.0])[0]
        free = self._slopes([0.0, 1.0, -2.0 + eps, 0.0])[0]
        assert clipped == 3.0
        assert free < 3.0

    def test_last_end_mirrors_the_first(self) -> None:
        assert "end slope zero last" in self._labels([5.0, 4.0, 1.0, 0.0])

    def test_two_knots_have_no_kink(self) -> None:
        assert pchip_kink_rows([1.0, 1.0], [0.0, 1.0]) == []


class TestFinish:
    """Test the finish through fit."""

    def test_tie_is_held_and_matches_the_tied_optimum(
        self, tie: tuple[AgeData, FitResult]
    ) -> None:
        data, result = tie
        assert result.converged
        assert result.convergence_test == FINISH_TEST
        assert result.method == "pchip-newton"
        assert result.held_kinks == ("birth knot0 = knot1",)
        assert not result.at_interior_optimum
        assert result.birth_values[0] == pytest.approx(result.birth_values[1])
        problem = _problem(data)
        free = result.birth_values

        def build(v: np.ndarray) -> np.ndarray:
            return np.array([v[0], v[0], v[1], v[2], *[v[3]] * 4])

        v0 = np.array([free[0], free[2], free[3], result.death_values[0]])
        assert result.log_likelihood >= _best_nearby(problem, build, v0) - 1e-6

    def test_bounds_are_held_and_stay_finite(
        self, bound: tuple[AgeData, FitResult]
    ) -> None:
        data, result = bound
        assert result.converged
        assert result.held_bounds == ("birth.knot0 lower", "birth.knot3 lower")
        assert result.held_kinks == ("birth end slope zero last",)
        assert result.birth_values[0] < 1e-9
        assert result.birth_values[3] < 1e-9
        assert np.isfinite(result.log_likelihood)
        assert np.all(np.isfinite(result.free_values))
        again = _fit(data, init=result)
        assert again.log_likelihood == pytest.approx(result.log_likelihood, abs=1e-6)
        problem = _problem(data)
        free = result.birth_values

        def build(v: np.ndarray) -> np.ndarray:
            return np.array(
                [
                    result.birth_values[0],
                    v[0],
                    v[1],
                    result.birth_values[3],
                    *[v[2]] * 4,
                ]
            )

        v0 = np.array([free[1], free[2], result.death_values[0]])
        assert result.log_likelihood >= _best_nearby(problem, build, v0) - 1e-6

    def test_log_likelihood_does_not_depend_on_the_floor(
        self, bound: tuple[AgeData, FitResult], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data, result = bound
        for floor in (1e-7, 1e-11):
            monkeypatch.setattr(pchip_finish, "BOUND_FLOOR", floor)
            other = _fit(data)
            assert other.converged
            assert other.log_likelihood == pytest.approx(
                result.log_likelihood, abs=1e-5
            )

    def test_smooth_fit_takes_the_ordinary_path(self) -> None:
        result = _fit(_data(0, [0.006, 0.004, 0.004, 0.002]))
        assert result.converged
        assert result.method == "trust-exact"
        assert result.convergence_test == "gradient"
        assert result.held_kinks == result.held_bounds == ()
        assert result.at_interior_optimum

    def test_a_kink_that_should_be_released_is_released(self) -> None:
        data = _data(0, [0.006, 0.004, 0.004, 0.002])
        free = _fit(data)
        problem = _problem(data)
        natural = free.natural.copy()
        natural[2] = natural[1]  # start on a tie that is not an optimum
        x0 = np.asarray(problem.compiled.reduce(jnp.asarray(natural)))
        finish = pchip_finish.make_finisher(problem, _MODEL, penalty=fitting._PENALTY)
        assert finish is not None
        outcome = finish(x0, float(problem.nll(jnp.asarray(x0))))
        assert outcome is not None
        assert outcome.converged
        assert outcome.kinks == outcome.bounds == ()
        assert -outcome.nll == pytest.approx(free.log_likelihood, abs=1e-6)

    def test_a_rising_rate_is_held_only_near_a_finite_cap(self) -> None:
        problem = _problem(_data(0, _FALLING))
        finisher = pchip_finish._Finisher(
            problem,
            _MODEL,
            fitting._PENALTY,
            pchip_finish._pchip_rates(_MODEL, problem.compiled),
        )
        rates = np.full(finisher.n_free, 0.004)
        rising = pchip_finish._Eval(0.0, -np.ones_like(rates), -np.ones_like(rates))

        def held(cap: float) -> list[str]:
            finisher.hi = np.full_like(rates, cap)
            z = finisher._prepare(rates)
            rows = finisher._bound_rows(z, rising, crawling=False)
            return [row.kind for row in rows]

        assert held(np.inf) == []
        assert held(1.05 * 0.004) == []
        assert held(0.004) == ["upper"] * len(rates)

    def test_a_failed_finish_returns_the_earlier_point(
        self, bound: tuple[AgeData, FitResult], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data, _ = bound
        monkeypatch.setattr(
            fitting, "make_finisher", lambda *_a, **_k: lambda _x, _n: None
        )
        stalled = _fit(data, max_iter=3)
        assert not stalled.converged
        assert stalled.method == "trust-exact"
        assert stalled.held_kinks == stalled.held_bounds == ()

    def test_a_worse_finish_is_not_taken(
        self, bound: tuple[AgeData, FitResult], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data, _ = bound

        def worse(x: np.ndarray, nll: float) -> FinishOutcome:
            return FinishOutcome(x, nll + 1.0, 0.0, 1, 1, True, (), (), "worse")

        monkeypatch.setattr(fitting, "make_finisher", lambda *_a, **_k: worse)
        result = _fit(data, max_iter=3)
        assert not result.converged
        assert result.method == "trust-exact"

    def test_free_knot_times_take_the_ordinary_path(self) -> None:
        model = BirthDeathModel.spline(FreeKnots(1, _T, min_spacing=50.0), "pchip")
        problem = fitting._prepare_problem(
            [_data(0, _FALLING)],
            model,
            Constraints().compile(model.params),
            condition_on_survival=True,
            n_nodes=_NODES,
            pad_to_bucket=True,
            hessian_mode="fwd-rev",
            tol=1e-6,
        )
        assert pchip_finish.make_finisher(problem, model, penalty=1e20) is None
