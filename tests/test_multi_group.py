"""Test independent groups with shared rates: the acceptance tests of the spec."""

# Acceptance test 3 ("bare data unchanged") is the existing suite: every other
# test module passes a bare ``AgeData`` with its expected values untouched, so
# no test is added for it here.
#
# Every test is a strict xfail until the grouped interface exists.  The
# implementer removes ``NOT_IMPLEMENTED`` from each test (and fixes the helper
# marked "private" below if its target moved).
#
# Expected cost once implemented (single-group costs measured on the baseline
# with an Apple-silicon laptop CPU; grouped costs are estimates, not measured):
# eager evaluation of one range group on the quadrature backend with
# disasters is about 2 s the first time a shape is seen, one single-group
# ``fit`` on it about 4 s, one exact-backend evaluation under 1 s.
# The non-slow tests should together take about 90 s (an estimate: the
# reference sums alone cost about 20 s); the slow tests (7 and the parallel half
# of 8) about 2 minutes.

import dataclasses
import functools
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.optimize
import scipy.stats
from hypothesis import given, settings
from hypothesis import strategies as st
from numpyro.infer.util import potential_energy

from bdpinf.inference import (
    AgeData,
    BayesianMCMCConfig,
    BayesianPriorConfig,
    BirthDeathModel,
    Constraints,
    FreeKnots,
    PiecewiseLinearModel,
    bayesian,
    fit,
    fit_bayesian,
    fit_knots,
    likelihood_surface,
    log_likelihood_rates,
    profile_likelihood_interval,
)
from bdpinf.models.disasters import Disasters
from bdpinf.models.rate_functions import PiecewiseConstantRate, PiecewiseLinearRate
from bdpinf.simulation.age_sampling import simulate_ages_from_rates

NOT_IMPLEMENTED = pytest.mark.xfail(
    strict=True, reason="multi-group not implemented (S3b)"
)

RTOL_SUM = 1e-10  # spec: relative tolerance of the sum identity

# Fixture A: interval-censored ages, marginalised spine, rates that vary in
# time (linear), two disasters, groups of unequal sizes.
# The general-rate (quadrature) backend runs.
T_A = 60.0
DISASTERS_A = Disasters.at([20.0, 45.0], [0.3, 0.2])
NATURAL_A = jnp.array([0.07, 0.10, 0.05, 0.06])  # birth knots, death knots
RANGE_WIDTH = 6.0

# Fixture B: exact ages, piecewise-constant rates (exact epoch-wise backend).
T_B = 50.0
EPOCHS_B = (25.0, T_B)
NATURAL_B = jnp.array([0.06, 0.10, 0.04, 0.05])  # birth per epoch, death per epoch


def _rates_a() -> tuple[PiecewiseLinearRate, PiecewiseLinearRate]:
    times = jnp.array([T_A])
    return (
        PiecewiseLinearRate.continuous(NATURAL_A[:2], times),
        PiecewiseLinearRate.continuous(NATURAL_A[2:], times),
    )


def _rates_b() -> tuple[PiecewiseConstantRate, PiecewiseConstantRate]:
    times = jnp.array(EPOCHS_B)
    return (
        PiecewiseConstantRate(NATURAL_B[:2], times),
        PiecewiseConstantRate(NATURAL_B[2:], times),
    )


def _model_a() -> BirthDeathModel:
    return BirthDeathModel.piecewise_linear([T_A]).with_disasters(DISASTERS_A)


def _model_b() -> BirthDeathModel:
    return BirthDeathModel.piecewise_constant(list(EPOCHS_B))


def _populations(
    birth: PiecewiseLinearRate | PiecewiseConstantRate,
    death: PiecewiseLinearRate | PiecewiseConstantRate,
    n_groups: int,
    *,
    first_seed: int,
    sizes: tuple[int, int],
    disasters: Disasters | None = None,
) -> list[np.ndarray]:
    """Simulate surviving populations (spine first) with sizes inside ``sizes``.

    Seeds run consecutively from ``first_seed``, so the result is deterministic.
    Sizes are bounded to keep the fixtures small; they still differ by group.
    """
    out: list[np.ndarray] = []
    seed = first_seed
    while len(out) < n_groups:
        rng = np.random.default_rng(seed)
        seed += 1
        sample = simulate_ages_from_rates(birth, death, rng, disasters=disasters)
        if sizes[0] <= sample.population <= sizes[1]:
            out.append(sample.all_ages)
    return out


def _censor(ages: np.ndarray, seed: int, end_time: float) -> AgeData:
    """Interval-censor ``ages`` into ranges of width ``RANGE_WIDTH``."""
    rng = np.random.default_rng(seed)
    lo = np.clip(ages - rng.uniform(0.0, RANGE_WIDTH, ages.size), 0.0, end_time - 1e-3)
    hi = np.minimum(lo + RANGE_WIDTH, end_time)
    return AgeData.from_ranges(lo, hi, end_time)


@functools.cache
def _range_groups(n_groups: int = 3) -> tuple[AgeData, ...]:
    birth, death = _rates_a()
    ordered = _populations(
        birth,
        death,
        n_groups,
        first_seed=500,
        sizes=(4, 25),
        disasters=DISASTERS_A,
    )
    assert len({len(a) for a in ordered}) > 1 or n_groups == 1
    return tuple(_censor(a, 900 + i, T_A) for i, a in enumerate(ordered))


@functools.cache
def _exact_ordered(n_groups: int = 6) -> tuple[np.ndarray, ...]:
    birth, death = _rates_b()
    ordered = _populations(birth, death, n_groups, first_seed=0, sizes=(4, 30))
    assert len({len(a) for a in ordered}) > 1
    return tuple(ordered)


@functools.cache
def _exact_groups(n_groups: int = 6) -> tuple[AgeData, ...]:
    """Exact ages, spine unknown."""
    return tuple(AgeData.from_groups([a], T_B) for a in _exact_ordered(n_groups))


def _known_spine(ages: np.ndarray) -> AgeData:
    return AgeData.from_groups([ages], T_B, is_ordered=True)


def _single_sum(
    groups: Sequence[AgeData], model: BirthDeathModel, natural: jax.Array
) -> jax.Array:
    """Return the sum of single-group log-likelihoods (the baseline reference)."""
    birth, death = model.rates(natural)
    return sum(
        log_likelihood_rates(g, birth, death, disasters=model.disasters) for g in groups
    )


def _grouped(
    groups: Sequence[AgeData], model: BirthDeathModel, natural: jax.Array
) -> jax.Array:
    birth, death = model.rates(natural)
    return log_likelihood_rates(groups, birth, death, disasters=model.disasters)


def _assert_close(actual: object, expected: object, rtol: float) -> None:
    """Relative closeness with an atol of ``rtol`` times the largest magnitude.

    A pure relative tolerance fails on gradient or Hessian entries that are
    zero in exact arithmetic and about 1e-14 in floating point.
    """
    exp = np.asarray(expected, dtype=np.float64)
    scale = float(np.max(np.abs(exp))) if exp.size else 1.0
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float64), exp, rtol=rtol, atol=rtol * scale
    )


# --- Bayesian helper (private) ---------------------------------------------
# ``fit_bayesian`` exposes no log-density, so the NumPyro model it builds is
# captured by spying on ``bayesian._run_nuts``.
# Assumes: ``fit_bayesian`` calls ``_run_nuts(numpyro_model, ...)`` with the
# model callable first, and the model has one sample site ``free_params`` on the
# unconstrained scale (as in the baseline).  Update this helper if that moves.

_TINY_CHAIN = BayesianMCMCConfig(
    num_samples=5, warmup_steps=5, num_chains=1, disable_progressbar=True
)


def _potential(
    monkeypatch: pytest.MonkeyPatch,
    data: AgeData | Sequence[AgeData],
    model: BirthDeathModel,
    free: jax.Array,
) -> float:
    captured: list[object] = []
    real = bayesian._run_nuts

    def spy(numpyro_model: object, *args: object, **kwargs: object) -> object:
        captured.append(numpyro_model)
        return real(numpyro_model, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(bayesian, "_run_nuts", spy)
    fit_bayesian(data, model, mcmc=_TINY_CHAIN, rng_seed=0)  # type: ignore[arg-type]
    return float(potential_energy(captured[0], (), {}, {"free_params": free}))


def _log_prior(model: BirthDeathModel, free: np.ndarray) -> float:
    """Return the Normal log-prior of the default configuration at ``free``."""
    locs, scales = BayesianPriorConfig().resolve(model)
    return float(np.sum(scipy.stats.norm.logpdf(free, locs, scales)))


class TestMultiGroup:
    """Test the grouped interface against the spec's twelve acceptance tests."""

    # 1. Sum --------------------------------------------------------------
    # rtol 1e-10 is the spec's.  Quadrature nodes and terms are identical for
    # grouped and single evaluation, so differences are summation order,
    # about 1e-15 relative; derivatives of ~1e2 terms stay below 1e-12.
    @NOT_IMPLEMENTED
    @pytest.mark.parametrize("fixture", ["A", "B"])
    def test_sum(self, fixture: str) -> None:
        if fixture == "A":
            groups, model, natural = _range_groups(3), _model_a(), NATURAL_A
        else:
            groups, model, natural = _exact_groups(4), _model_b(), NATURAL_B

        def grouped(x: jax.Array) -> jax.Array:
            return _grouped(groups, model, x)

        def reference(x: jax.Array) -> jax.Array:
            return _single_sum(groups, model, x)

        _assert_close(grouped(natural), reference(natural), RTOL_SUM)
        _assert_close(
            jax.jit(jax.grad(grouped))(natural),
            jax.jit(jax.grad(reference))(natural),
            RTOL_SUM,
        )
        _assert_close(
            jax.jit(jax.hessian(grouped))(natural),
            jax.jit(jax.hessian(reference))(natural),
            RTOL_SUM,
        )

    # 2. One group ---------------------------------------------------------
    # Log-likelihood and the Bayesian log-density are evaluations: rtol 1e-10.
    # Optimiser outputs: the fit stops at gradient tolerance 1e-6, and a
    # stacked-and-padded path may take different steps, so estimates agree to
    # rtol 1e-5 and knot times to 1e-2 time units (range 50); the optimum value
    # is flat in the estimate (second order), so rtol 1e-9.
    @NOT_IMPLEMENTED
    def test_one_group_equals_bare(self, monkeypatch: pytest.MonkeyPatch) -> None:
        bare = _exact_groups(6)[0]
        model = _model_b()
        birth, death = _rates_b()
        np.testing.assert_allclose(
            log_likelihood_rates([bare], birth, death),  # type: ignore[arg-type]
            log_likelihood_rates(bare, birth, death),
            rtol=RTOL_SUM,
        )
        one, many = fit([bare], model), fit(bare, model)  # type: ignore[arg-type]
        np.testing.assert_allclose(one.log_likelihood, many.log_likelihood, rtol=1e-9)
        np.testing.assert_allclose(
            [one.params[n] for n in model.names],
            [many.params[n] for n in model.names],
            rtol=1e-5,
        )
        knot_model = BirthDeathModel.piecewise_constant(
            FreeKnots(1, T_B, bounds=(10.0, 40.0))
        )
        knots_one = fit_knots([bare], knot_model, seed=0)  # type: ignore[arg-type]
        knots_bare = fit_knots(bare, knot_model, seed=0)
        np.testing.assert_allclose(
            knots_one.knot_times, knots_bare.knot_times, atol=1e-2
        )
        free = jnp.log(NATURAL_B)
        np.testing.assert_allclose(
            _potential(monkeypatch, [bare], model, free),
            _potential(monkeypatch, bare, model, free),
            rtol=RTOL_SUM,
        )

    # 3. Bare data unchanged: the existing suite (see the module comment).

    # 4. Order -----------------------------------------------------------
    # Reordering changes only the order of G = 6 summands of size ~1e2:
    # rounding of a few ulp, so rtol 1e-12.
    @NOT_IMPLEMENTED
    def test_order_does_not_matter(self) -> None:
        groups = list(_exact_groups(6))
        birth, death = _rates_b()
        base = float(log_likelihood_rates(groups, birth, death))  # type: ignore[arg-type]
        rng = np.random.default_rng(7)
        for _ in range(3):
            permuted = [groups[i] for i in rng.permutation(len(groups))]
            value = float(log_likelihood_rates(permuted, birth, death))  # type: ignore[arg-type]
            np.testing.assert_allclose(value, base, rtol=1e-12)

    # 5. Per-group values --------------------------------------------------
    # Evaluations of identical terms: rtol 1e-10 entry by entry; the stored
    # FitResult values are re-evaluated at the estimate, rtol 1e-9.
    @NOT_IMPLEMENTED
    def test_per_group_values(self) -> None:
        from bdpinf.inference import group_log_likelihoods

        groups = list(_exact_groups(6))
        birth, death = _rates_b()
        singles = np.array(
            [float(log_likelihood_rates(g, birth, death)) for g in groups]
        )
        per_group = np.asarray(group_log_likelihoods(groups, birth, death))
        assert per_group.shape == (len(groups),)
        np.testing.assert_allclose(per_group, singles, rtol=RTOL_SUM)
        total = float(log_likelihood_rates(groups, birth, death))  # type: ignore[arg-type]
        np.testing.assert_allclose(per_group.sum(), total, rtol=RTOL_SUM)
        assert np.asarray(group_log_likelihoods(groups[0], birth, death)).shape == (1,)

        result = fit(groups, _model_b())  # type: ignore[arg-type]
        at_estimate = np.asarray(
            group_log_likelihoods(groups, result.birth, result.death)
        )
        assert len(result.group_log_likelihoods) == len(groups)
        np.testing.assert_allclose(result.group_log_likelihoods, at_estimate, rtol=1e-9)
        np.testing.assert_allclose(
            sum(result.group_log_likelihoods), result.log_likelihood, rtol=1e-9
        )

    # 6. Mixed kinds ---------------------------------------------------------
    # A range group, an exact-age unknown-spine group and a known-spine group
    # on the fixture B rates; the sum is an evaluation: rtol 1e-10.
    @NOT_IMPLEMENTED
    def test_mixed_kinds(self) -> None:
        ordered = _exact_ordered(6)
        range_group = _censor(ordered[0], 11, T_B)
        unknown = AgeData.from_groups([ordered[1]], T_B)
        known = _known_spine(ordered[2])
        birth, death = _rates_b()
        expected = sum(
            float(log_likelihood_rates(g, birth, death))
            for g in (range_group, unknown, known)
        )
        mixed = log_likelihood_rates([range_group, unknown, known], birth, death)  # type: ignore[arg-type]
        np.testing.assert_allclose(float(mixed), expected, rtol=RTOL_SUM)

    # 7. Recovery ------------------------------------------------------------
    # R = 40 repetitions of 20 groups; per parameter at least 32 of 40
    # intervals (80%) must contain the truth.
    # Nominal coverage is 95%, but Wald intervals on the unconstrained scale
    # run a few points low in samples of ~120 ages, so the share is set well
    # under nominal.
    # With true coverage 0.95 one parameter falls below 32 with probability
    # 1.3e-4 (binomial), both about 2.6e-4: seeded, so this is the chance that
    # a different seed set would fail.
    # True coverage 0.75 would fail with probability 0.70.
    @NOT_IMPLEMENTED
    @pytest.mark.slow
    def test_recovery_wald_coverage(self) -> None:
        truth = np.array([0.08, 0.05])
        model = BirthDeathModel.piecewise_constant([T_B])
        times = jnp.array([T_B])
        birth = PiecewiseConstantRate(jnp.array([truth[0]]), times)
        death = PiecewiseConstantRate(jnp.array([truth[1]]), times)
        repetitions, n_groups, required = 40, 20, 32
        hits = np.zeros(2, dtype=int)
        for rep in range(repetitions):
            ordered = _populations(
                birth,
                death,
                n_groups,
                first_seed=10_000 + 1_000 * rep,
                sizes=(1, 10_000),
            )
            groups = [AgeData.from_groups([a], T_B) for a in ordered]
            result = fit(groups, model)  # type: ignore[arg-type]
            intervals = result.confidence_intervals(0.95)
            assert intervals is not None
            for k, name in enumerate(model.names):
                lo, hi = intervals[name]
                hits[k] += lo <= truth[k] <= hi
        assert np.all(hits >= required), hits

    # 8. Knots ---------------------------------------------------------------
    # Birth jumps 0.02 -> 0.10 at t = 30 (window 60), death 0.02, 15 groups.
    # Argmax of the summed log-likelihood over the knot, rates at the truth,
    # lies within 3 of 30 for four seed sets; the fitted rates are free, so the
    # tolerance is 6 (twice the observed worst case).
    @NOT_IMPLEMENTED
    def test_knot_recovery(self) -> None:
        groups, model = _knot_fixture()
        found = fit_knots(groups, model, seed=0)  # type: ignore[arg-type]
        assert abs(float(found.knot_times[0]) - KNOT_TRUTH) <= KNOT_TOLERANCE

    # Spawning workers costs imports and a compilation per process: slow.
    @NOT_IMPLEMENTED
    @pytest.mark.slow
    def test_knot_recovery_thorough_parallel(self) -> None:
        groups, model = _knot_fixture()
        found = fit_knots(groups, model, thorough=True, workers=2, seed=0)  # type: ignore[arg-type]
        assert np.isfinite(found.log_likelihood)
        assert abs(float(found.knot_times[0]) - KNOT_TRUTH) <= KNOT_TOLERANCE

    # 9. Profile and surface ---------------------------------------------------
    # Surface: evaluations of identical terms, rtol 1e-10.
    # Profile endpoint: the reference maximises with scipy (xtol 1e-8) and the
    # library refits to gradient tolerance 1e-6; endpoints on a rate of ~0.1
    # agree to rtol 2e-3 (the likelihood is ~quadratic there, so a 1e-6 error
    # in the profile value moves an endpoint by about 1e-3 relative).
    @NOT_IMPLEMENTED
    def test_profile_and_surface(self) -> None:
        groups = list(_constant_groups())
        model = BirthDeathModel.piecewise_constant([T_B])
        result = fit(groups, model)  # type: ignore[arg-type]

        reference = jax.jit(lambda x: _single_sum(groups, model, jnp.exp(x)))

        x_name, y_name = model.names
        grid_x = result.params[x_name] * np.array([0.8, 1.0, 1.25])
        grid_y = result.params[y_name] * np.array([0.9, 1.0, 1.1])
        surface = likelihood_surface(
            result,
            groups,
            x_name,
            y_name,
            x_values=grid_x,
            y_values=grid_y,  # type: ignore[arg-type]
        )
        expected = np.array(
            [
                [float(reference(jnp.log(jnp.array([x, y])))) for x in grid_x]
                for y in grid_y
            ]
        )
        np.testing.assert_allclose(surface.log_likelihoods, expected, rtol=RTOL_SUM)

        best = scipy.optimize.minimize(
            lambda x: -float(reference(jnp.asarray(x))),
            np.log([result.params[x_name], result.params[y_name]]),
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12},
        )
        drop = 0.5 * scipy.stats.chi2.ppf(0.95, 1)

        def profile_gap(log_birth: float) -> float:
            inner = scipy.optimize.minimize_scalar(
                lambda log_death: -float(reference(jnp.array([log_birth, log_death]))),
                bracket=(best.x[1] - 0.1, best.x[1] + 0.1),
                tol=1e-10,
            )
            return float(-inner.fun) + drop + best.fun  # = ll_profile - (ll_max - drop)

        centre = float(best.x[0])
        lo = scipy.optimize.brentq(profile_gap, centre - 3.0, centre)
        hi = scipy.optimize.brentq(profile_gap, centre, centre + 3.0)
        got = profile_likelihood_interval(result, groups, x_name)  # type: ignore[arg-type]
        np.testing.assert_allclose(got, np.exp([lo, hi]), rtol=2e-3)

    # 10. Bayesian -----------------------------------------------------------
    # The potential energy is an evaluation of identical terms: rtol 1e-10.
    # The chain only has to run (5 + 5 draws, one chain, finite output).
    @NOT_IMPLEMENTED
    def test_bayesian_potential(self, monkeypatch: pytest.MonkeyPatch) -> None:
        groups = list(_exact_groups(6))
        model = _model_b()
        free = jnp.log(NATURAL_B) + jnp.array([0.1, -0.1, 0.05, 0.0])
        chain = fit_bayesian(groups, model, mcmc=_TINY_CHAIN, rng_seed=0)  # type: ignore[arg-type]
        assert np.all(np.isfinite(chain.samples))
        compiled = Constraints().compile(model.params)
        log_lik = float(_grouped(groups, model, compiled.expand(free)))
        expected = -(log_lik + _log_prior(model, np.asarray(free)))
        np.testing.assert_allclose(
            _potential(monkeypatch, groups, model, free), expected, rtol=RTOL_SUM
        )

    # 11. Errors -------------------------------------------------------------
    # The message must contain the offending index (or the word "empty").
    @NOT_IMPLEMENTED
    @pytest.mark.parametrize("call", ["log_likelihood_rates", "fit", "fit_bayesian"])
    def test_errors_name_the_group(self, call: str) -> None:
        groups = list(_exact_groups(3))
        model = _model_b()
        birth, death = _rates_b()

        def run(data: list[object]) -> object:
            if call == "log_likelihood_rates":
                return log_likelihood_rates(data, birth, death)  # type: ignore[arg-type]
            if call == "fit":
                return fit(data, model)  # type: ignore[arg-type]
            return fit_bayesian(data, model, mcmc=_TINY_CHAIN)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match=r"(?i)empty"):
            run([])
        other_window = AgeData.from_groups([_exact_ordered(6)[0]], T_B + 10.0)
        with pytest.raises(ValueError, match=_INDEX_1):
            run([groups[0], other_window, groups[2]])
        with pytest.raises(ValueError, match=_INDEX_2):
            run([groups[0], groups[1], np.array([1.0, 2.0])])

    # 12. Compilation count --------------------------------------------------
    # The rate family counts calls of ``build``, which the objective makes once
    # per trace (value, gradient, Hessian each trace once per compiled shape).
    # Assumes: ``fit`` accepts a model subclass with an extra field (part of
    # the objective cache key, so each G gets a fresh compilation), traces the
    # objective by calling ``model.rates``, and does not call ``build`` a
    # data-dependent number of times outside traces.
    # Eager ``build`` calls (starting values, the result object) are the same
    # for any G.
    # G = 2 and G = 12 have unequal sizes; compare the counts, not their value.
    @NOT_IMPLEMENTED
    def test_compilation_count_is_independent_of_group_count(self) -> None:
        ordered = _populations(
            *_linear_rates_plain(), 12, first_seed=300, sizes=(3, 14)
        )
        assert len({len(a) for a in ordered[:2]}) == 2
        assert len({len(a) for a in ordered}) > 4
        counts = {}
        for tag, n_groups in enumerate((2, 12)):
            groups = [AgeData.from_groups([a], T_C) for a in ordered[:n_groups]]
            model = _counting_model(tag)
            _BUILD_CALLS[0] = 0
            fit(groups, model)  # type: ignore[arg-type]
            counts[n_groups] = _BUILD_CALLS[0]
        assert counts[2] > 0
        assert counts[2] == counts[12], counts


_INDEX_1 = r"(?i)(group\w*|index)\W{0,3}1\b"
_INDEX_2 = r"(?i)(group\w*|index)\W{0,3}2\b"

KNOT_TRUTH = 30.0
KNOT_TOLERANCE = 6.0


@functools.cache
def _knot_fixture() -> tuple[tuple[AgeData, ...], BirthDeathModel]:
    end = 60.0
    times = jnp.array([KNOT_TRUTH, end])
    birth = PiecewiseConstantRate(jnp.array([0.02, 0.10]), times)
    death = PiecewiseConstantRate(jnp.array([0.02, 0.02]), times)
    ordered = _populations(birth, death, 15, first_seed=1000, sizes=(3, 60))
    groups = tuple(AgeData.from_groups([a], end) for a in ordered)
    model = BirthDeathModel.piecewise_constant(FreeKnots(1, end, bounds=(15.0, 50.0)))
    return groups, model


@functools.cache
def _constant_groups() -> tuple[AgeData, ...]:
    times = jnp.array([T_B])
    birth = PiecewiseConstantRate(jnp.array([0.08]), times)
    death = PiecewiseConstantRate(jnp.array([0.05]), times)
    ordered = _populations(birth, death, 5, first_seed=2000, sizes=(4, 40))
    return tuple(AgeData.from_groups([a], T_B) for a in ordered)


# Fixture for test 12: exact ages, linear rates (quadrature backend), no
# disasters; ``T_C`` is the window.
T_C = 40.0
_BUILD_CALLS = [0]


def _linear_rates_plain() -> tuple[PiecewiseLinearRate, PiecewiseLinearRate]:
    times = jnp.array([T_C])
    return (
        PiecewiseLinearRate.continuous(jnp.array([0.06, 0.09]), times),
        PiecewiseLinearRate.continuous(jnp.array([0.05, 0.05]), times),
    )


@dataclasses.dataclass(frozen=True)
class _CountingLinear(PiecewiseLinearModel):
    """Linear family that counts ``build`` calls; ``tag`` separates cache keys."""

    tag: int = 0

    def build(
        self, values: jax.Array, epoch_end_times: jax.Array | None = None
    ) -> PiecewiseLinearRate:
        _BUILD_CALLS[0] += 1
        return super().build(values, epoch_end_times)


def _counting_model(tag: int) -> BirthDeathModel:
    family = _CountingLinear((T_C,), True, 0.0, tag=tag)
    return BirthDeathModel(family, family)


class TestGroupProperties:
    """Test property-based invariances of the grouped log-likelihood."""

    @NOT_IMPLEMENTED
    @settings(max_examples=10, derandomize=True, deadline=None, database=None)
    @given(data=st.data())
    def test_order_invariance(self, data: st.DataObject) -> None:
        pool = _exact_groups(6)
        chosen = data.draw(
            st.lists(st.integers(0, 5), min_size=1, max_size=6, unique=True)
        )
        shuffled = data.draw(st.permutations(chosen))
        birth, death = _rates_b()
        straight = log_likelihood_rates([pool[i] for i in chosen], birth, death)  # type: ignore[arg-type]
        permuted = log_likelihood_rates([pool[i] for i in shuffled], birth, death)  # type: ignore[arg-type]
        np.testing.assert_allclose(float(permuted), float(straight), rtol=1e-12)

    # Known spines: one count term and one spine per group, so a sequence of
    # single-group ``AgeData`` equals ``from_groups(..., is_ordered=True)`` on
    # the same arrays (true on the baseline for the pooled side).
    # This is not claimed for unknown spines, where the pooled form has one
    # spine in total (spec section 7).
    @NOT_IMPLEMENTED
    @settings(max_examples=10, derandomize=True, deadline=None, database=None)
    @given(data=st.data())
    def test_split_equals_concatenation_for_known_spines(
        self, data: st.DataObject
    ) -> None:
        ordered = _exact_ordered(6)
        chosen = data.draw(
            st.lists(st.integers(0, 5), min_size=1, max_size=6, unique=True)
        )
        birth, death = _rates_b()
        pooled = AgeData.from_groups([ordered[i] for i in chosen], T_B, is_ordered=True)
        split = [_known_spine(ordered[i]) for i in chosen]
        np.testing.assert_allclose(
            float(log_likelihood_rates(split, birth, death)),  # type: ignore[arg-type]
            float(log_likelihood_rates(pooled, birth, death)),
            rtol=RTOL_SUM,
        )
