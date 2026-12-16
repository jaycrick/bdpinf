"""Test the cheap-node search of fit_knots, its check and the fallback."""

import logging
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from bdpinf.inference import knots as knots_module
from bdpinf.inference.constraints import Constraints
from bdpinf.inference.fitting import log_likelihood_at
from bdpinf.inference.knots import (
    KnotFitResult,
    MethodResult,
    _node_check_passes,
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
    groups = [simulate_ages_from_rates(birth, death, rng) for _ in range(5)]
    return AgeData.from_groups(
        [np.asarray(g.non_spine_ages) for g in groups],
        _T,
        spine_ages=[float(g.spine_age) for g in groups],
    )


@pytest.fixture(scope="module")
def model() -> BirthDeathModel:
    """One free knot on piecewise-linear rates (quadrature backend)."""
    return BirthDeathModel.piecewise_linear(FreeKnots(1, _T, min_spacing=10.0))


def _methods(values: dict[str, float]) -> dict[str, tuple[MethodResult, Any]]:
    empty = np.zeros(1)
    return {
        name: (MethodResult(empty, value, 0.0, 0), empty)
        for name, value in values.items()
    }


class TestNodeCheck:
    """Test the rule that compares the search values with the full values."""

    def test_values_within_tolerance_pass(self) -> None:
        found = _methods({"a": -10.0, "b": -12.0})
        assert _node_check_passes(found, {"a": -10.04, "b": -11.97}, 0.05)

    def test_a_large_difference_fails(self) -> None:
        found = _methods({"a": -10.0})
        assert not _node_check_passes(found, {"a": -10.2}, 0.05)

    def test_a_non_finite_value_fails(self) -> None:
        found = _methods({"a": -10.0})
        assert not _node_check_passes(found, {"a": float("nan")}, 0.05)

    def test_a_change_of_order_fails(self) -> None:
        found = _methods({"a": -10.0, "b": -10.06})
        assert not _node_check_passes(found, {"a": -10.04, "b": -10.02}, 0.05)

    def test_methods_within_tolerance_may_swap(self) -> None:
        found = _methods({"a": -10.00, "b": -10.02})
        assert _node_check_passes(found, {"a": -10.02, "b": -10.00}, 0.05)


class TestEightNodes:
    """Test where eight nodes are accurate and where they are not."""

    @staticmethod
    def _gap(rate: float, end: float, ages: np.ndarray) -> float:
        groups = AgeData.from_groups([ages[1:]], end, spine_ages=[float(ages[0])])
        model = BirthDeathModel.piecewise_linear(FreeKnots(1, end, min_spacing=50.0))
        natural = model.constant_natural(rate, 0.8 * rate, [0.5 * end])
        values = [
            log_likelihood_at([groups], model, Constraints(), natural, n_nodes=n)
            for n in (8, 32)
        ]
        return abs(values[0] - values[1])

    def test_modest_rates_agree(self) -> None:
        ages = np.linspace(5.0, 95.0, 12)
        assert self._gap(0.05, _T, ages) < 1e-6

    def test_large_rates_over_a_long_segment_disagree(self) -> None:
        ages = np.linspace(20.0, 1480.0, 12)
        assert self._gap(0.5, 1500.0, ages) > 0.05


_COARSE = {"seed": 0, "knot_tol": 10.0, "polish": False}


@pytest.fixture(scope="module")
def full(data: AgeData, model: BirthDeathModel) -> KnotFitResult:
    """One search at the full node count, shared by the tests."""
    return fit_knots(data, model, search_nodes=None, **_COARSE)


class TestSearchNodes:
    """Test the search at few nodes, the check and the rerun."""

    def test_accurate_search_runs_without_fallback(
        self, data: AgeData, model: BirthDeathModel, full: KnotFitResult
    ) -> None:
        result = fit_knots(data, model, **_COARSE)
        assert not result.node_fallback
        assert result.search_nodes == 8
        assert result.log_likelihood == pytest.approx(full.log_likelihood, abs=1e-6)
        np.testing.assert_allclose(result.knot_times, full.knot_times, atol=1e-3)

    def test_none_searches_at_the_full_count(self, full: KnotFitResult) -> None:
        assert not full.node_fallback
        assert full.search_nodes == knots_module.DEFAULT_NODES

    def test_failed_check_reruns_at_the_full_count(
        self,
        data: AgeData,
        model: BirthDeathModel,
        full: KnotFitResult,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        real = knots_module._node_values
        calls: list[int] = []

        def off(job: Any, found: Any, n_nodes: int) -> dict[str, float]:
            calls.append(n_nodes)
            return {k: v + 1.0 for k, v in real(job, found, n_nodes).items()}

        monkeypatch.setattr(knots_module, "_node_values", off)
        with (
            caplog.at_level(logging.WARNING, logger=knots_module.logger.name),
            pytest.warns(UserWarning, match="rerunning the search"),
        ):
            result = fit_knots(data, model, **_COARSE)
        assert calls == [knots_module.DEFAULT_NODES]
        assert any("rerunning the search" in r.message for r in caplog.records)
        assert result.node_fallback
        assert result.search_nodes == knots_module.DEFAULT_NODES
        # The rerun starts from the cheap result, so it may beat the cold search.
        assert result.log_likelihood >= full.log_likelihood - 1e-6
        check = log_likelihood_at(
            [data],
            model,
            Constraints(),
            result.fit.natural,
            n_nodes=knots_module.DEFAULT_NODES,
        )
        assert result.log_likelihood == pytest.approx(check, abs=1e-6)

    def test_invalid_options_are_rejected(
        self, data: AgeData, model: BirthDeathModel
    ) -> None:
        with pytest.raises(ValueError, match="node_tol"):
            fit_knots(data, model, node_tol=-1.0)
        with pytest.raises(ValueError, match="search_nodes"):
            fit_knots(data, model, search_nodes=0)
