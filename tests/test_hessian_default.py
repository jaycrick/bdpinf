"""Test that the default Hessian mode agrees with forward-over-forward."""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bdpinf.inference import AgeData, BirthDeathModel, Constraints, fit
from bdpinf.inference import fitting as fitting_module
from bdpinf.models.math_general import DEFAULT_NODES
from bdpinf.models.rate_functions import PiecewiseConstantRate
from bdpinf.simulation import simulate_ages_from_rates

END = 100.0
EPOCHS = [30.0, 60.0, END]
KINDS = ["pl", "pchip", "cubic_natural", "cubic_clamped", "quadratic", "cubic_hermite"]
_prepare_problem = fitting_module._prepare_problem  # compares modes


@pytest.fixture(scope="module")
def data() -> AgeData:
    """Three simulated groups with known spines."""
    times = jnp.array([50.0, END])
    birth = PiecewiseConstantRate(jnp.array([0.05, 0.015]), times)
    death = PiecewiseConstantRate(jnp.array([0.01, 0.01]), times)
    rng = np.random.default_rng(0)
    groups = [simulate_ages_from_rates(birth, death, rng) for _ in range(3)]
    return AgeData.from_groups(
        [np.asarray(g.non_spine_ages, dtype=np.float64) for g in groups],
        END,
        spine_ages=[float(g.spine_age) for g in groups],
    )


def _model(kind: str) -> BirthDeathModel:
    if kind == "pl":
        return BirthDeathModel.piecewise_linear(EPOCHS)
    return BirthDeathModel.spline(EPOCHS, kind, "linear")


class TestHessianDefault:
    """Test the default Hessian mode and node count."""

    def test_defaults(self) -> None:
        params = inspect.signature(fit).parameters
        assert params["hessian_mode"].default == "fwd-rev"
        assert fitting_module.DEFAULT_HESSIAN_MODE == "fwd-rev"
        assert params["n_nodes"].default == DEFAULT_NODES

    @pytest.mark.parametrize("kind", KINDS)
    def test_default_matches_fwd_fwd(self, kind: str, data: AgeData) -> None:
        model = _model(kind)
        constraints = Constraints()
        start = fit(
            data,
            model,
            constraints=constraints,
            compute_covariance=False,
            constrained=False,
            max_iter=2,
        )
        default_mode = inspect.signature(fit).parameters["hessian_mode"].default
        compiled = constraints.compile(model.params)
        x = jnp.asarray(compiled.reduce(np.asarray(start.natural)))

        def problem(mode: str) -> object:
            return _prepare_problem(
                [data],
                model,
                compiled,
                condition_on_survival=True,
                n_nodes=DEFAULT_NODES,
                pad_to_bucket=True,
                tol=1e-6,
                hessian_mode=mode,
            )

        default, exact = problem(default_mode), problem("fwd-fwd")
        assert float(default.nll(x)) == pytest.approx(float(exact.nll(x)), abs=1e-9)  # type: ignore[attr-defined]
        grad = jax.grad(default.nll)(x)  # type: ignore[attr-defined]
        grad_exact = jax.grad(exact.nll)(x)  # type: ignore[attr-defined]
        np.testing.assert_allclose(grad, grad_exact, rtol=1e-8, atol=1e-8)
        h, h_exact = np.asarray(default.hessian(x)), np.asarray(exact.hessian(x))  # type: ignore[attr-defined]
        scale = float(np.max(np.abs(h_exact)))
        assert float(np.max(np.abs(h - h_exact))) <= 1e-7 * scale
