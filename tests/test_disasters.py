"""Test disasters in the exact and quadrature likelihoods, the fitter and simulators."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from bdsurv import PiecewiseConstant
from bdsurv import log_survival_probability as bdsurv_log_survival

from bdpinf.inference import AgeData, BirthDeathModel, fit
from bdpinf.inference.likelihood import log_likelihood_rates
from bdpinf.models import math_general as mg
from bdpinf.models import math_nested as mn
from bdpinf.models.disasters import DeathWithDisasters, Disasters
from bdpinf.models.math_age_densities import non_spine_age_cdf, spine_age_cdf
from bdpinf.models.math_age_masses import range_log_masses
from bdpinf.models.math_extinction import calculate_extinction_pr
from bdpinf.models.rate_functions import PiecewiseConstantRate, PiecewiseLinearRate
from bdpinf.simulation import simulate_birth_death, simulate_birth_death_lifespans
from bdpinf.simulation.age_sampling import simulate_ages_from_rates
from bdpinf.simulation.forward import to_bdsurv_rate

T = 6.0
TIMES = jnp.array([3.0, T])
BIRTH = jnp.array([1.0, 1.3])
DEATH = jnp.array([0.5, 0.4])
TWO = Disasters.at([2.0, 4.0], [0.5, 0.3])
AGES = jnp.array([0.5, 1.0, 1.9, 2.5, 3.5, 4.5, 5.0, 5.9])
PULSE_EPS = 1e-7


def _pulse_arrays(
    eps: float = PULSE_EPS,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the two disasters as death-rate pulses ``m / eps`` of width ``eps``."""
    m1, m2 = -math.log(0.5), -math.log(0.7)
    times = jnp.array([2.0, 2.0 + eps, 3.0, 4.0, 4.0 + eps, T])
    birth = jnp.array([1.0, 1.0, 1.0, 1.3, 1.3, 1.3])
    death = jnp.array([0.5, 0.5 + m1 / eps, 0.5, 0.4, 0.4 + m2 / eps, 0.4])
    return birth, death, times


def _pc_rates() -> tuple[PiecewiseConstantRate, PiecewiseConstantRate]:
    return PiecewiseConstantRate(BIRTH, TIMES), PiecewiseConstantRate(DEATH, TIMES)


def _linear_rates(
    pulse: bool,
) -> tuple[PiecewiseLinearRate, PiecewiseLinearRate]:
    """Linear rates; with ``pulse`` the disaster at 2.5 is a narrow pulse."""
    if not pulse:
        times = jnp.array([T])
        return (
            PiecewiseLinearRate(jnp.array([0.8]), jnp.array([1.4]), times),
            PiecewiseLinearRate(jnp.array([0.6]), jnp.array([0.3]), times),
        )
    eps, m = PULSE_EPS, -math.log(0.6)
    times = jnp.array([2.5, 2.5 + eps, T])

    def line(v0: float, v1: float, t: float) -> float:
        return v0 + (v1 - v0) * t / T

    b = [line(0.8, 1.4, t) for t in (0.0, 2.5, 2.5 + eps, T)]
    d = [line(0.6, 0.3, t) for t in (0.0, 2.5, 2.5 + eps, T)]
    return (
        PiecewiseLinearRate(
            jnp.array([b[0], b[1], b[2]]), jnp.array([b[1], b[2], b[3]]), times
        ),
        PiecewiseLinearRate(
            jnp.array([d[0], d[1] + m / eps, d[2]]),
            jnp.array([d[1], d[2] + m / eps, d[3]]),
            times,
        ),
    )


# Ranges whose edges sit exactly on the disaster ages T - 2 = 4 and T - 4 = 2,
# as lower edges, upper edges and both (issue #14).
EDGE_LOWER = jnp.array([4.0, 2.0, 2.0, 1.0, 3.0, 0.5])
EDGE_UPPER = jnp.array([5.0, 3.0, 4.0, 2.0, 4.0, 6.0])
SHIFT = 1e-9


def _terms_both_rates() -> dict[str, mg.AgeTerms]:
    """Return the general-backend terms for linear and constant rates, with TWO."""
    birth, death = _linear_rates(pulse=False)
    pc_birth, pc_death = _pc_rates()
    return {
        "linear": mg.terms_for(birth, death, disasters=TWO),
        "constant, quadrature": mg.terms_for(
            pc_birth, pc_death, disasters=TWO, method="quadrature"
        ),
    }


def _all_quantities(terms: mg.AgeTerms) -> list[jax.Array]:
    return [
        mn.log_nested_w_total(terms),
        terms.log_i_total,
        mg.non_spine_log_density(terms, AGES),
        mg.spine_log_density(terms, AGES),
        mg.spine_log_atom(terms),
    ]


class TestDisasters:
    """Test disasters in the likelihood, the fitter and the simulators."""

    def test_zero_probability_is_no_disaster(self) -> None:
        zero = Disasters.at([2.0, 4.0], [0.0, 0.0])
        with_zero = mn.nested_terms(BIRTH, DEATH, TIMES, zero)
        without = mn.nested_terms(BIRTH, DEATH, TIMES)
        for a, b in zip(
            _all_quantities(with_zero), _all_quantities(without), strict=True
        ):
            np.testing.assert_allclose(a, b, rtol=1e-12)

    def test_exact_backend_is_the_pulse_limit(self) -> None:
        exact = mn.nested_terms(BIRTH, DEATH, TIMES, TWO)
        pulse = mn.nested_terms(*_pulse_arrays())
        for a, b in zip(_all_quantities(exact), _all_quantities(pulse), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-6)

    def test_quadrature_matches_exact_backend(self) -> None:
        birth, death = _pc_rates()
        exact = mg.terms_for(birth, death, disasters=TWO)
        quad = mg.terms_for(birth, death, method="quadrature", disasters=TWO)
        assert isinstance(exact, mn.NestedTerms)
        assert isinstance(quad, mg.GeneralTerms)
        for a, b in zip(_all_quantities(exact), _all_quantities(quad), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)

    def test_quadrature_with_linear_rates_is_the_pulse_limit(self) -> None:
        birth, death = _linear_rates(pulse=False)
        atom = mg.terms_for(birth, death, disasters=Disasters.at(2.5, 0.4))
        pb, pd = _linear_rates(pulse=True)
        pulse = mg.terms_for(pb, pd)
        for a, b in zip(_all_quantities(atom), _all_quantities(pulse), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-5)

    def test_wrapped_death_rate_is_unwrapped(self) -> None:
        birth, death = _pc_rates()
        wrapped = mg.terms_for(birth, DeathWithDisasters(death, TWO))
        assert isinstance(wrapped, mn.NestedTerms)
        np.testing.assert_allclose(
            mn.log_nested_w_total(wrapped),
            mn.log_nested_w_total(mg.terms_for(birth, death, disasters=TWO)),
        )
        with pytest.raises(ValueError, match="given twice"):
            mg.terms_for(
                birth,
                DeathWithDisasters(death, TWO),
                disasters=Disasters.at(1.0, 0.1),
            )

    def test_extinction_matches_bdsurv(self) -> None:
        # Independent implementations: the W map here, the I atoms in bdsurv.
        p0 = float(calculate_extinction_pr(BIRTH, DEATH, TIMES, disasters=TWO))
        log_s = bdsurv_log_survival(
            PiecewiseConstant(np.asarray(BIRTH), np.asarray(TIMES)),
            PiecewiseConstant(np.asarray(DEATH), np.asarray(TIMES)),
            T,
            disasters=TWO,
        )
        assert p0 == pytest.approx(-math.expm1(log_s), rel=1e-9)

    def test_age_laws_have_unit_mass(self) -> None:
        birth, death = _linear_rates(pulse=False)
        one = Disasters.at(2.5, 0.4)
        ns = float(non_spine_age_cdf(jnp.array(T), birth, death, disasters=one))
        sp = float(spine_age_cdf(jnp.array(T), birth, death, disasters=one))
        assert ns == pytest.approx(1.0, abs=1e-8)
        assert sp == pytest.approx(1.0, abs=1e-8)

    def test_grad_and_jit_with_disasters(self) -> None:
        data = AgeData.from_groups([jnp.array([0.4, 1.2, 2.8, 4.5])], T)

        def loglik(params: jax.Array) -> jax.Array:
            birth = PiecewiseConstantRate(params[:2], TIMES)
            death = PiecewiseConstantRate(params[2:], TIMES)
            return log_likelihood_rates(data, birth, death, disasters=TWO)

        params = jnp.concatenate([BIRTH, DEATH])
        value = jax.jit(loglik)(params)
        assert value == pytest.approx(float(loglik(params)), rel=1e-12)
        grad = jax.grad(loglik)(params)
        assert bool(jnp.all(jnp.isfinite(grad)))

    def test_traced_epoch_times(self) -> None:
        # Free knots trace the epoch end times; disaster epochs are then sorted in.
        def log_w(tau: jax.Array) -> jax.Array:
            times = jnp.concatenate([tau[None], jnp.array([T])])
            return mn.log_nested_w_total(mn.nested_terms(BIRTH, DEATH, times, TWO))

        for tau in (1.0, 3.0, 5.0):
            jitted = float(jax.jit(log_w)(jnp.asarray(tau)))
            assert jitted == pytest.approx(float(log_w(jnp.asarray(tau))), rel=1e-12)

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="before the terminal time"):
            mn.nested_terms(BIRTH, DEATH, TIMES, Disasters.at(T, 0.1))
        with pytest.raises(TypeError, match="Disasters or None"):
            mn.nested_terms(BIRTH, DEATH, TIMES, (2.0, 0.1))  # type: ignore[arg-type]
        model = BirthDeathModel.piecewise_constant([T])
        with pytest.raises(ValueError, match="before the terminal time"):
            model.with_disasters(Disasters.at(7.0, 0.1))
        with pytest.raises(TypeError, match=r"disasters=\.\.\."):
            to_bdsurv_rate(DeathWithDisasters(_pc_rates()[1], TWO))

    def test_fit_with_known_disasters_recovers_rates(self) -> None:
        rng = np.random.default_rng(7)
        birth = PiecewiseConstantRate(jnp.array([1.2]), jnp.array([T]))
        death = PiecewiseConstantRate(jnp.array([0.4]), jnp.array([T]))
        one = Disasters.at(3.0, 0.6)
        groups = [
            simulate_ages_from_rates(birth, death, rng, disasters=one).all_ages
            for _ in range(150)
        ]
        data = AgeData.from_groups(groups, T, is_ordered=True)
        model = BirthDeathModel.piecewise_constant([T])
        known = fit(data, model.with_disasters(one), compute_covariance=False)
        ignored = fit(data, model, compute_covariance=False)
        assert known.converged
        assert known.model.disasters == one
        lam, mu = known.params["birth.v0"], known.params["death.v0"]
        assert lam == pytest.approx(1.2, rel=0.15)
        assert mu == pytest.approx(0.4, abs=0.2)
        # Data from a disaster fit better with it than without it.
        assert known.log_likelihood > ignored.log_likelihood

    def test_simulated_process_keeps_its_disasters(self) -> None:
        process = simulate_birth_death(
            1.0, 0.5, T, random_seed=1, ensure_non_extinct=True, disasters=TWO
        )
        assert process.disasters == TWO
        lifespans = simulate_birth_death_lifespans(
            1.0, 0.5, T, random_seed=1, ensure_non_extinct=True, disasters=TWO
        )
        assert lifespans.disasters == TWO
        with_rates = simulate_birth_death(
            PiecewiseConstantRate(jnp.array([1.0]), jnp.array([T])),
            PiecewiseConstantRate(jnp.array([0.5]), jnp.array([T])),
            random_seed=2,
            ensure_non_extinct=True,
            disasters=TWO,
        )
        value = float(with_rates.log_likelihood())
        with_rates.disasters = None
        assert value != pytest.approx(float(with_rates.log_likelihood()))

    def test_population_mean_matches_simulation(self) -> None:
        # E[Z_T] = exp(Gamma(0, T]) with the atoms; Gillespie with disasters.
        n = 1500
        sizes = np.array(
            [
                int(
                    simulate_birth_death(1.0, 0.5, T, random_seed=s, disasters=TWO)
                    .records["survived"]
                    .sum()
                )
                for s in range(n)
            ]
        )
        terms = mn.nested_terms(jnp.array([1.0]), jnp.array([0.5]), jnp.array([T]), TWO)
        mean = math.exp(float(terms.gamma_total))
        assert abs(sizes.mean() - mean) < 4 * sizes.std() / math.sqrt(n)
        p0 = float(
            calculate_extinction_pr(
                jnp.array([1.0]), jnp.array([0.5]), jnp.array([T]), disasters=TWO
            )
        )
        se = math.sqrt(p0 * (1 - p0) / n)
        assert abs(np.mean(sizes == 0) - p0) < 4 * se

    def test_range_edges_on_a_disaster_age(self) -> None:
        # Both age CDFs are continuous at a disaster, so a range edge exactly
        # on a disaster age must give the masses of the edge moved off it.
        for name, terms in _terms_both_rates().items():
            ns, sp = range_log_masses(terms, EDGE_LOWER, EDGE_UPPER)
            ns_q, sp_q = range_log_masses(
                terms, EDGE_LOWER, EDGE_UPPER, quadrature=True
            )
            for shift in (-SHIFT, SHIFT):
                lo = jnp.where(
                    jnp.isin(EDGE_LOWER, jnp.array([2.0, 4.0])),
                    EDGE_LOWER + shift,
                    EDGE_LOWER,
                )
                hi = jnp.where(
                    jnp.isin(EDGE_UPPER, jnp.array([2.0, 4.0])),
                    EDGE_UPPER + shift,
                    EDGE_UPPER,
                )
                ns_off, sp_off = range_log_masses(terms, lo, hi)
                np.testing.assert_allclose(sp, sp_off, atol=1e-6, err_msg=name)
                np.testing.assert_allclose(ns, ns_off, atol=1e-6, err_msg=name)
            assert bool(jnp.all(jnp.isfinite(sp))), name
            np.testing.assert_allclose(sp, sp_q, atol=1e-8, err_msg=name)
            np.testing.assert_allclose(ns, ns_q, atol=1e-8, err_msg=name)

    def test_values_at_a_disaster_time_are_left_limits(self) -> None:
        # At s = t_d exactly every quantity takes its value just before the
        # disaster, in both backends: W jumps there, the CDFs do not.
        pc_birth, pc_death = _pc_rates()
        exact = mg.terms_for(pc_birth, pc_death, disasters=TWO)
        times = jnp.array([2.0, 4.0])
        before = times - SHIFT
        for name, terms in _terms_both_rates().items():
            for fn in (
                mg.log_nested_w,
                mg.log_spine_cdf_kernel,
                mg.log_non_spine_cdf_kernel,
            ):
                if fn is not mg.log_nested_w and isinstance(terms, mn.NestedTerms):
                    continue
                np.testing.assert_allclose(
                    fn(terms, times), fn(terms, before), atol=1e-7, err_msg=name
                )
            ages = T - times
            np.testing.assert_allclose(
                mg.age_log_densities(terms, ages),
                mg.age_log_densities(terms, ages + SHIFT),
                atol=1e-7,
                err_msg=name,
            )
        quadrature = _terms_both_rates()["constant, quadrature"]
        np.testing.assert_allclose(
            mg.log_nested_w(quadrature, times),
            mg.log_nested_w(exact, times),
            atol=1e-10,
        )

    def test_likelihood_with_a_range_edge_on_a_disaster_age(self) -> None:
        birth, death = _linear_rates(pulse=False)
        on = AgeData.from_ranges(EDGE_LOWER, EDGE_UPPER, T)
        off = AgeData.from_ranges(
            jnp.where(EDGE_LOWER == 4.0, 4.0 + SHIFT, EDGE_LOWER),
            jnp.where(EDGE_UPPER == 4.0, 4.0 - SHIFT, EDGE_UPPER),
            T,
        )
        value = log_likelihood_rates(on, birth, death, disasters=TWO)
        assert bool(jnp.isfinite(value))
        np.testing.assert_allclose(
            value, log_likelihood_rates(off, birth, death, disasters=TWO), atol=1e-6
        )
