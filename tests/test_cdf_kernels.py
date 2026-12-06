"""Test the one-integral cumulative kernels of the range masses against the two-integral ones."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bdpinf.models import math_general as mg
from bdpinf.models.disasters import Disasters
from bdpinf.models.rate_functions import PiecewiseLinearRate

_END = 10.0
_TIMES = jnp.array([4.0, _END])
_S = jnp.concatenate(
    [
        jnp.array([0.0, 1e-9, 1e-4, 3.0, 4.0, 7.0, _END - 1e-6, _END]),
        jnp.linspace(0.01, 9.99, 101),
    ]
)
_DISASTERS = Disasters.at([3.0, 7.0], [0.5, 0.3])
_SHAPES = {
    "grow-decline": ([1.2, 0.3, 0.6], [0.3, 0.9, 0.5]),
    "subcritical": ([0.05, 0.02, 0.04], [0.9, 1.2, 0.8]),
    "birth-to-zero": ([2.0, 1.0, 0.0], [0.01, 0.01, 0.01]),
}


def _terms(
    shape: str, scale: float, disasters: Disasters | None = None
) -> mg.GeneralTerms:
    birth, death = _SHAPES[shape]
    terms = mg.terms_for(
        PiecewiseLinearRate.continuous(scale * jnp.array(birth), _TIMES),
        PiecewiseLinearRate.continuous(scale * jnp.array(death), _TIMES),
        disasters=disasters,
    )
    assert isinstance(terms, mg.GeneralTerms)
    return terms


class TestCdfKernels:
    """Test ``log_cdf_kernels``."""

    @pytest.mark.parametrize("shape", list(_SHAPES))
    @pytest.mark.parametrize("scale", [1e-3, 0.1, 1.0, 5.0])
    @pytest.mark.parametrize("disasters", [None, _DISASTERS])
    def test_matches_two_integral_kernels(
        self, shape: str, scale: float, disasters: Disasters | None
    ) -> None:
        terms = _terms(shape, scale, disasters)
        log_g, log_h = mg.log_cdf_kernels(terms, _S)
        np.testing.assert_allclose(
            log_g, mg.log_non_spine_cdf_kernel(terms, _S), rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            log_h, mg.log_spine_cdf_kernel(terms, _S), rtol=1e-10, atol=1e-10
        )

    def test_large_extinction_odds(self) -> None:
        # Grows then falls steeply: I(T) ~ e^31, where deriving I(s) from the
        # tail would cancel; the two-integral G (a short head integral) agrees
        # with a 50-digit mpmath reference to 1e-13 here.
        terms = _terms("grow-decline", 30.0)
        assert float(terms.log_i_total) > 30.0
        log_g, log_h = mg.log_cdf_kernels(terms, _S)
        np.testing.assert_allclose(
            log_g, mg.log_non_spine_cdf_kernel(terms, _S), rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            log_h, mg.log_spine_cdf_kernel(terms, _S), rtol=1e-10, atol=1e-10
        )

    def test_kernels_sum_to_survival_scale(self) -> None:
        # G/E + H/E = 1 + I(T) with E = exp(-Lambda(s, T] + Gamma(0, T]).
        terms = _terms("grow-decline", 1.0, _DISASTERS)
        log_g, log_h = mg.log_cdf_kernels(terms, _S)
        log_e = -terms.birth.integral(_S, _END) + terms.gamma_total
        np.testing.assert_allclose(
            jnp.logaddexp(log_g, log_h) - log_e,
            jnp.logaddexp(0.0, terms.log_i_total),
            rtol=1e-12,
        )

    def test_gradient_finite_at_edges(self) -> None:
        def total(scale: jax.Array) -> jax.Array:
            birth, death = _SHAPES["grow-decline"]
            terms = mg.terms_for(
                PiecewiseLinearRate.continuous(scale * jnp.array(birth), _TIMES),
                PiecewiseLinearRate.continuous(scale * jnp.array(death), _TIMES),
                disasters=_DISASTERS,
            )
            log_g, log_h = mg.log_cdf_kernels(terms, _S)
            return jnp.where(log_g > -1e29, log_g, 0.0).sum() + log_h.sum()

        assert bool(jnp.isfinite(jax.grad(total)(jnp.float64(1.0))))
