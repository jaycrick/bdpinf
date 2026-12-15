"""Test guard-aware profile fits, spaced joint fits and the brent stopping rules."""

import jax.numpy as jnp
import numpy as np
import pytest

from bdpinf.inference import knots as knots_module
from bdpinf.inference.constraints import Constraints
from bdpinf.inference.fitting import fit
from bdpinf.inference.knots import (
    _has_wall,
    _KnotOrder,
    _OrderedKnotModel,
    fit_knots,
)
from bdpinf.inference.likelihood import AgeData
from bdpinf.inference.rate_models import BirthDeathModel, FreeKnots
from bdpinf.models.rate_functions import PiecewiseConstantRate
from bdpinf.simulation.age_sampling import simulate_ages_from_rates

_T = 100.0


@pytest.fixture(scope="module")
def data() -> AgeData:
    """Simulate groups whose birth rate drops at 50."""
    times = jnp.array([50.0, _T])
    birth = PiecewiseConstantRate(jnp.array([0.09, 0.02]), times)
    death = PiecewiseConstantRate(jnp.array([0.01, 0.01]), times)
    rng = np.random.default_rng(3)
    groups = [simulate_ages_from_rates(birth, death, rng) for _ in range(12)]
    return AgeData.from_groups(
        [np.asarray(g.non_spine_ages) for g in groups],
        _T,
        spine_ages=[float(g.spine_age) for g in groups],
    )


def _spacing(times: np.ndarray) -> float:
    return float(np.min(np.diff(np.sort(times))))


class TestKnotOrder:
    """Test the ordered parametrisation of the knots."""

    @pytest.mark.parametrize("spacing", [0.0, 15.0])
    def test_round_trip(self, spacing: float) -> None:
        order = _KnotOrder((0.0,) * 3, (_T,) * 3, spacing, (None, None, None))
        times = np.array([10.0, 40.0, 90.0])
        back = order.times(jnp.asarray(order.fractions(times)))
        np.testing.assert_allclose(back, times, rtol=1e-5)

    @pytest.mark.parametrize("spacing", [0.0, 15.0])
    def test_every_share_keeps_order_and_spacing(self, spacing: float) -> None:
        order = _KnotOrder((0.0,) * 3, (_T,) * 3, spacing, (None, None, None))
        rng = np.random.default_rng(0)
        for _ in range(200):
            times = np.asarray(order.times(jnp.asarray(rng.uniform(0, 1, 3))))
            assert times[0] >= 0.0
            assert times[-1] <= _T
            assert np.all(np.diff(times) >= spacing)
            assert np.all(np.diff(times) >= 0)

    def test_fixed_knot_is_respected(self) -> None:
        order = _KnotOrder((0.0,) * 3, (_T,) * 3, 10.0, (None, 50.0, None))
        rng = np.random.default_rng(1)
        for _ in range(100):
            times = np.asarray(order.times(jnp.asarray(rng.uniform(0, 1, 2))))
            assert times[1] == 50.0
            assert times[0] <= 40.0
            assert times[2] >= 60.0


class TestProfileFitsAtTheGuard:
    """Test that profile fits of spline rates give constrained values."""

    @pytest.fixture
    def case(self, data: AgeData) -> tuple[BirthDeathModel, AgeData]:
        model = BirthDeathModel.spline(
            FreeKnots(2, _T, min_spacing=10.0), "cubic_natural", "linear"
        )
        return model, data

    def test_spline_models_have_a_wall(
        self, case: tuple[BirthDeathModel, AgeData]
    ) -> None:
        assert _has_wall(case[0])
        assert not _has_wall(BirthDeathModel.piecewise_linear(FreeKnots(2, _T)))
        assert not _has_wall(BirthDeathModel.spline(FreeKnots(2, _T), "pchip"))

    def test_profile_value_matches_the_constrained_fit(
        self, case: tuple[BirthDeathModel, AgeData]
    ) -> None:
        model, groups = case
        job = knots_module._Search(
            (groups,), model, Constraints(), [0, 1], 4, 0, None, {}
        )
        search = knots_module._KnotSearch(job)
        for placement in ([30.0, 70.0], [20.0, 60.0], [10.0, 90.0]):
            free = np.array(placement)
            value = search.profile(free)
            reference = fit(
                groups,
                model,
                constraints=Constraints(
                    fixed={"tau0": placement[0], "tau1": placement[1]}
                ),
                compute_covariance=False,
            )
            assert value == pytest.approx(reference.log_likelihood, abs=0.05)


class TestSpacedJointFits:
    """Test that joint fits keep the minimum spacing."""

    @pytest.mark.parametrize("spacing", [0.0, 25.0])
    def test_ordered_fit_never_breaks_the_spacing(
        self, data: AgeData, spacing: float
    ) -> None:
        model = BirthDeathModel.piecewise_linear(
            FreeKnots(3, _T, min_spacing=spacing, initial=(30.0, 55.0, 80.0))
        )
        order = _KnotOrder((0.0,) * 3, (_T,) * 3, spacing, (None, None, None))
        ordered = _OrderedKnotModel(
            model.birth, model.death, model.knots, model.disasters, order
        )
        start = model.constant_natural(0.05, 0.02, [30.0, 55.0, 80.0])
        init = np.concatenate(
            [np.asarray(start)[:-3], order.fractions([30.0, 55.0, 80.0])]
        )
        result = fit(data, ordered, init=init, compute_covariance=False)
        times = np.asarray(order.times(jnp.asarray(result.natural[-3:])))
        assert np.all(np.diff(times) >= spacing)
        assert np.isfinite(result.log_likelihood)

    def test_search_returns_spaced_knots(self, data: AgeData) -> None:
        model = BirthDeathModel.piecewise_linear(FreeKnots(3, _T, min_spacing=20.0))
        result = fit_knots(data, model, n_candidates=8, seed=0)
        assert _spacing(result.knot_times) >= 20.0 - 1e-6


class TestBrent:
    """Test where the coordinate search starts and when it stops."""

    def test_starts_at_the_best_start(
        self, data: AgeData, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(knots_module, "_THOROUGH_METHODS", ("brent",))
        model = BirthDeathModel.piecewise_linear(FreeKnots(2, _T, min_spacing=10.0))
        best = fit_knots(data, model, thorough=True, workers=1, seed=0)
        result = fit_knots(
            data,
            model,
            thorough=True,
            workers=1,
            seed=0,
            starts=[best.knot_times],
            knot_tol=1.0,
            ll_tol=1e-3,
        )
        assert result.log_likelihood >= best.log_likelihood - 1e-6
        np.testing.assert_allclose(result.knot_times, best.knot_times, atol=2.0)

    def test_coarse_tolerances_do_fewer_fits(
        self, data: AgeData, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(knots_module, "_THOROUGH_METHODS", ("brent",))
        model = BirthDeathModel.piecewise_linear(FreeKnots(2, _T, min_spacing=10.0))
        fine = fit_knots(data, model, thorough=True, workers=1, knot_tol=0.01)
        coarse = fit_knots(data, model, thorough=True, workers=1, knot_tol=5.0)
        assert (
            coarse.method_results["brent"].n_fits <= fine.method_results["brent"].n_fits
        )
