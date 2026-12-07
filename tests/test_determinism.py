"""Test that fit and fit_knots return identical results for identical calls."""

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from bdpinf.inference import fitting
from bdpinf.inference import knots as knots_module
from bdpinf.inference.constraints import Constraints
from bdpinf.inference.fitting import FitResult, fit
from bdpinf.inference.knots import fit_knots
from bdpinf.inference.likelihood import AgeData
from bdpinf.inference.rate_models import BirthDeathModel, FreeKnots
from bdpinf.models.rate_functions import PiecewiseConstantRate
from bdpinf.simulation.age_sampling import simulate_ages_from_rates

_T = 100.0
_D15 = Constraints(fixed={"birth.knot2": 0.0})


def _spline_data(n: int = 200, seed: int = 3) -> AgeData:
    """Interval-censored years 100-1100 with a density that falls to the wall."""
    rng = np.random.default_rng(seed)
    grid = np.arange(100, 1100)
    density = np.interp(grid, [100, 400, 700, 1100], [1, 3, 0.2, 0.05])
    early = rng.choice(grid, size=n, p=density / density.sum())
    return AgeData.from_year_ranges(
        early,
        early + rng.integers(0, 80, size=n),
        start_year=100,
        observation_year=1100,
    )


def _data() -> AgeData:
    """Simulate 25 groups whose birth rate drops at 50."""
    times = jnp.array([50.0, _T])
    birth = PiecewiseConstantRate(jnp.array([0.09, 0.02]), times)
    death = PiecewiseConstantRate(jnp.array([0.01, 0.01]), times)
    rng = np.random.default_rng(3)
    groups = [simulate_ages_from_rates(birth, death, rng) for _ in range(25)]
    return AgeData.from_groups(
        [np.asarray(g.non_spine_ages) for g in groups],
        _T,
        spine_ages=[float(g.spine_age) for g in groups],
    )


class TestDeterminism:
    @pytest.mark.slow
    def test_fit_seeds_the_constrained_post_step(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seeds: list[int | None] = []

        def stub(*_a: object, **kwargs: object) -> None:
            seeds.append(kwargs["seed"])  # type: ignore[arg-type]
            raise RuntimeError  # the fit falls back to the plain result

        monkeypatch.setattr(fitting, "refine_constrained", stub)
        data = _spline_data()
        model = BirthDeathModel.spline([400.0, 1000.0], "cubic_clamped")
        for _ in range(2):
            fit(data, model, constraints=_D15, compute_covariance=False)
        assert len(seeds) == 2
        assert seeds[0] is not None
        assert seeds[0] == seeds[1]

    def test_fit_repeats_bit_identically(self) -> None:
        data = _data()
        model = BirthDeathModel.piecewise_constant(FreeKnots(1, 100.0))
        first, second = (
            fit(data, model, n_starts=3, compute_covariance=False) for _ in range(2)
        )
        assert first.log_likelihood == second.log_likelihood
        assert first.params == second.params

    @pytest.mark.slow
    def test_fit_knots_seeds_every_inner_fit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_fit = knots_module.fit
        seeds: list[list[int | None]] = []

        def run() -> FitResult:
            calls: list[int | None] = []

            def spy(*args: Any, **kwargs: Any) -> FitResult:
                calls.append(kwargs.get("seed"))
                return real_fit(*args, **kwargs)

            monkeypatch.setattr(knots_module, "fit", spy)
            model = BirthDeathModel.piecewise_constant(FreeKnots(2, 100.0))
            result = fit_knots(_data(), model, seed=5)
            seeds.append(calls)
            return result

        first, second = run(), run()
        assert seeds[0]
        assert all(s is not None for s in seeds[0])
        assert seeds[0] == seeds[1]
        assert len(set(seeds[0])) > 1
        assert first.log_likelihood == second.log_likelihood
        np.testing.assert_array_equal(first.knot_times, second.knot_times)
