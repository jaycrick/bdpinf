"""Test the closed-form spine-to-non-spine density ratio against the two densities."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from bdsurv import PiecewiseConstant
from bdsurv.contour_conditioned import _log_spine_weights  # pyright: ignore[reportPrivateUsage]
from bdsurv.rates import resolve_rates

from bdpinf.models import math_general as mg
from bdpinf.models import math_nested as mn
from bdpinf.models.disasters import Disasters
from bdpinf.models.rate_functions import PiecewiseConstantRate, PiecewiseLinearRate

_END = 5.0
_AGES = jnp.concatenate([jnp.linspace(0.01, 4.99, 37), jnp.array([1.0, 3.0])])
_DISASTERS = Disasters.at([2.0, 4.0], [0.5, 0.3])


def _pc(birth: list[float], death: list[float]) -> tuple[jax.Array, ...]:
    times = jnp.linspace(_END / len(birth), _END, len(birth))
    return jnp.array(birth), jnp.array(death), times


def _linear() -> tuple[PiecewiseLinearRate, PiecewiseLinearRate]:
    times = jnp.array([2.0, _END])
    birth = PiecewiseLinearRate.continuous(jnp.array([1.2, 0.9, 0.6]), times)
    death = PiecewiseLinearRate.continuous(jnp.array([0.3, 0.8, 0.5]), times)
    return birth, death


def _assert_ratio_matches(terms: mg.AgeTerms, ages: jax.Array) -> None:
    log_f, log_ratio = mg.non_spine_log_density_and_spine_ratio(terms, ages)
    ref_f, ref_spine = mg.age_log_densities(terms, ages, atom_at_boundary=False)
    np.testing.assert_allclose(log_f, ref_f, rtol=1e-12, atol=1e-12)
    reference = np.asarray(ref_spine - ref_f)
    defined = ~np.isnan(reference)  # -inf - -inf where the birth rate is zero
    assert bool(jnp.all(~jnp.isnan(log_ratio)))
    np.testing.assert_allclose(
        np.asarray(log_ratio)[defined], reference[defined], rtol=1e-10, atol=1e-10
    )


class TestSpineRatio:
    """Test ``non_spine_log_density_and_spine_ratio`` on both backends."""

    @pytest.mark.parametrize(
        ("birth", "death"),
        [
            ([0.7], [0.4]),
            ([1.0], [1.0]),  # critical
            ([0.3], [0.9]),  # subcritical
            ([1.2, 0.8, 0.5, 1.1], [0.7, 1.1, 0.5, 0.2]),
            ([1.2, 0.0, 0.9], [0.0, 0.9, 0.4]),  # zero rates
        ],
    )
    def test_exact_backend(self, birth: list[float], death: list[float]) -> None:
        _assert_ratio_matches(mn.nested_terms(*_pc(birth, death)), _AGES)

    def test_exact_backend_with_disasters(self) -> None:
        terms = mn.nested_terms(*_pc([1.2, 0.8], [0.4, 0.6]), disasters=_DISASTERS)
        _assert_ratio_matches(terms, _AGES)

    def test_quadrature_backend(self) -> None:
        _assert_ratio_matches(mg.terms_for(*_linear()), _AGES)

    def test_quadrature_backend_with_disasters(self) -> None:
        terms = mg.terms_for(*_linear(), disasters=_DISASTERS)
        _assert_ratio_matches(terms, _AGES)

    def test_end_time_takes_continuous_limit(self) -> None:
        terms = mn.nested_terms(*_pc([0.7], [0.4]))
        _, log_ratio = mg.non_spine_log_density_and_spine_ratio(
            terms, jnp.array([_END])
        )
        expected = mn.log_nested_w_minus_one(terms) + mn.log_extinction_odds(terms)
        np.testing.assert_allclose(log_ratio[0], expected, rtol=1e-12)

    def test_proportional_to_bdsurv_spine_weights(self) -> None:
        birth, death, times = _pc([1.2, 0.8], [0.4, 0.6])
        terms = mn.nested_terms(birth, death, times, disasters=_DISASTERS)
        # bdsurv takes I at a disaster time as the right limit, bdpinf as the
        # left (issue #14), so ages born exactly at t_d are left out.
        ages = _AGES[:-2]
        _, log_ratio = mg.non_spine_log_density_and_spine_ratio(terms, ages)
        b, d, horizon = resolve_rates(
            PiecewiseConstant(np.asarray(birth), np.asarray(times)),
            PiecewiseConstant(np.asarray(death), np.asarray(times)),
            _END,
        )
        weights = _log_spine_weights(b, d, horizon, list(np.asarray(ages)), _DISASTERS)
        np.testing.assert_allclose(
            log_ratio - mn.log_nested_w_minus_one(terms), weights, rtol=1e-9
        )

    def test_gradient_matches_two_densities(self) -> None:
        def loss(values: jax.Array, *, fused: bool) -> jax.Array:
            b = PiecewiseConstantRate(values[:2], jnp.array([2.0, _END]))
            d = PiecewiseConstantRate(values[2:], jnp.array([2.0, _END]))
            terms = mg.terms_for(b, d)
            if fused:
                return jax.nn.logsumexp(
                    mg.non_spine_log_density_and_spine_ratio(terms, _AGES)[1]
                )
            log_f, log_spine = mg.age_log_densities(terms, _AGES)
            return jax.nn.logsumexp(log_spine - log_f)

        x = jnp.array([1.2, 0.8, 0.4, 0.6])
        fused = jax.grad(lambda v: loss(v, fused=True))(x)
        reference = jax.grad(lambda v: loss(v, fused=False))(x)
        np.testing.assert_allclose(fused, reference, rtol=1e-9)
