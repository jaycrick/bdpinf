"""Test warm starts across rate kinds."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from bdpinf.inference.knots import cross_kind_start, nested_start
from bdpinf.inference.likelihood import AgeData, log_likelihood_rates
from bdpinf.inference.rate_models import BirthDeathModel, FreeKnots, SplineKind
from bdpinf.models.rate_functions import PiecewiseConstantRate
from bdpinf.simulation.age_sampling import simulate_ages_from_rates

_T = 100.0
_KNOTS = [20.0, 50.0, 80.0]


@pytest.fixture(scope="module")
def data() -> AgeData:
    """Simulate a few groups under constant rates."""
    times = jnp.array([_T])
    birth = PiecewiseConstantRate(jnp.array([0.05]), times)
    death = PiecewiseConstantRate(jnp.array([0.02]), times)
    rng = np.random.default_rng(5)
    groups = [simulate_ages_from_rates(birth, death, rng) for _ in range(8)]
    return AgeData.from_groups(
        [np.asarray(g.non_spine_ages) for g in groups],
        _T,
        spine_ages=[float(g.spine_age) for g in groups],
    )


def _model(kind: SplineKind | str) -> BirthDeathModel:
    knots = FreeKnots(3, _T)
    if kind == "linear":
        return BirthDeathModel.piecewise_linear(knots)
    return BirthDeathModel.spline(knots, kind, kind)  # type: ignore[arg-type]


def _fit_stub(model: BirthDeathModel, values: dict[str, float]) -> SimpleNamespace:
    """Stand in for a fit: the rates of ``model`` at the named values."""
    vec = np.zeros(len(model.names))
    for i, name in enumerate(model.names):
        if name in values:
            vec[i] = values[name]
        elif name.startswith("tau"):
            vec[i] = _KNOTS[int(name[3:])]
        elif ".knot" in name:
            vec[i] = 0.03
    birth, death = model.rates(jnp.asarray(vec))
    return SimpleNamespace(birth=birth, death=death)


def _ll(data: AgeData, model: BirthDeathModel, natural: jnp.ndarray) -> float:
    birth, death = model.rates(natural)
    return float(log_likelihood_rates(data, birth, death))


class TestCrossKindStart:
    """Test the start of one rate kind from a fit of another."""

    def test_natural_to_clamped_is_exact(self, data: AgeData) -> None:
        source = _model("cubic_natural")
        values = {
            "birth.knot0": 0.06,
            "birth.knot1": 0.05,
            "birth.knot2": 0.03,
            "birth.knot4": 0.02,
            "death.knot1": 0.02,
        }
        stub = _fit_stub(source, values)
        target = _model("cubic_clamped")
        natural = cross_kind_start(target, stub, _KNOTS)
        assert jnp.allclose(natural, nested_start(target, stub, _KNOTS))
        expected = _ll(
            data, source, source.natural_from_rates(stub.birth, stub.death, _KNOTS)
        )
        assert _ll(data, target, natural) == pytest.approx(expected, abs=1e-10)

    @pytest.mark.parametrize("kind", ["pchip", "cubic_natural"])
    def test_linear_start_is_finite(self, data: AgeData, kind: str) -> None:
        stub = _fit_stub(_model("linear"), {"birth.knot4": 0.0})
        target = _model(kind)
        natural = cross_kind_start(target, stub, _KNOTS, fixed={"birth.knot4": 0.0})
        assert np.isfinite(_ll(data, target, natural))

    def test_dip_below_zero_is_repaired(self, data: AgeData) -> None:
        # A spike in a linear birth rate makes the natural cubic through its
        # knot values go negative next to it.
        spike = {
            "birth.knot0": 1e-4,
            "birth.knot1": 1e-4,
            "birth.knot2": 0.2,
            "birth.knot3": 1e-4,
            "birth.knot4": 1e-4,
        }
        stub = _fit_stub(_model("linear"), spike)
        target = _model("cubic_natural")
        raw = nested_start(target, stub, _KNOTS)
        assert float(jnp.min(target.rates(raw)[0].min_values())) < 0.0
        assert not np.isfinite(_ll(data, target, raw))
        natural = cross_kind_start(target, stub, _KNOTS)
        assert float(jnp.min(target.rates(natural)[0].min_values())) >= 0.0
        assert np.isfinite(_ll(data, target, natural))

    def test_clamped_slopes_are_repaired(self, data: AgeData) -> None:
        stub = _fit_stub(_model("linear"), {"birth.knot4": 0.0})
        target = _model("cubic_clamped")
        natural = cross_kind_start(target, stub, _KNOTS, fixed={"birth.knot4": 0.0})
        assert np.isfinite(_ll(data, target, natural))
