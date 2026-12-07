"""Test disasters in the conditioned simulators and the density-based age samplers."""

import math

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from bdsurv import (
    SplittingConfig,
    simulate_contour_given_ages,
    simulate_contour_given_population,
)
from scipy import stats

from bdpinf.analysis.validation_helpers import FitModelConfig, fit_single_model
from bdpinf.inference import BirthDeathModel
from bdpinf.models import math_nested as mn
from bdpinf.models.disasters import Disasters
from bdpinf.models.math_extinction import calculate_extinction_pr
from bdpinf.simulation import (
    simulate_bdp_ages_given_size,
    simulate_birth_death,
    simulate_survival_splitting,
)
from bdpinf.simulation.simulator import simulate_bdp_ages_from_distributions

LAM, MU, T = 1.0, 0.5, 8.0
TWO = Disasters.at([3.0, 6.0], [0.3, 0.6])
TERMS = mn.nested_terms(jnp.array([LAM]), jnp.array([MU]), jnp.array([T]), TWO)


def _cdf(log_density: np.ndarray, ages: np.ndarray) -> np.ndarray:
    """Return the normalised trapezoid CDF of a density on ``ages``."""
    density = np.exp(log_density)
    cdf = np.concatenate(
        [[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(ages))]
    )
    return cdf / cdf[-1]


def _age_grid() -> np.ndarray:
    """Return an age grid with both sides of each density jump."""
    jumps = T - np.asarray(TWO.times)
    grid = np.linspace(1e-9, T - 1e-9, 4001)
    return np.unique(np.concatenate([grid, jumps * (1 - 1e-12), jumps * (1 + 1e-12)]))


def _ks_against_theory(samples: np.ndarray, *, spine: bool) -> float:
    """Return the KS p-value of continuous ages against the theory with disasters."""
    ages = _age_grid()
    if spine:
        log_density = mn.spine_log_density(
            TERMS, jnp.asarray(ages), atom_at_boundary=False
        )
    else:
        log_density = mn.non_spine_log_density(TERMS, jnp.asarray(ages))
    cdf = _cdf(np.asarray(log_density), ages)
    result = stats.kstest(samples, lambda a: np.interp(a, ages, cdf))
    return float(result.pvalue)  # pyright: ignore[reportAttributeAccessIssue]


def _ages(records: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return the (spine, non-spine) ages at ``T`` of a records table."""
    alive = records[records["survived"]]
    ages = T - alive["creation_time"].to_numpy(np.float64)
    spine = alive["is_spine"].to_numpy(bool)
    return ages[spine], ages[~spine]


class TestDisastersConditioned:
    """Test the conditioned simulators and the age samplers against theory."""

    @pytest.mark.slow
    def test_contour_given_population_ages_match_theory(self) -> None:
        spine_ages, other_ages = [], []
        for seed in range(1500):
            tree = simulate_contour_given_population(LAM, MU, 4, T, seed, disasters=TWO)
            spine, rest = _ages(tree.records)
            spine_ages.extend(spine.tolist())
            other_ages.extend(rest.tolist())
        spine_arr = np.asarray(spine_ages)
        at_top = np.isclose(spine_arr, T)
        atom = math.exp(float(mn.spine_log_atom(TERMS)))
        se = math.sqrt(atom * (1 - atom) / spine_arr.size)
        assert abs(at_top.mean() - atom) < 4 * se + 1e-3
        assert _ks_against_theory(spine_arr[~at_top], spine=True) > 1e-3
        assert _ks_against_theory(np.asarray(other_ages), spine=False) > 1e-3

    @pytest.mark.slow
    def test_contour_given_ages_spine_choice_matches_density_ratio(self) -> None:
        ages = [0.5, 2.5, 4.5, 6.5]  # on both sides of the jumps at 2 and 5
        log_ratio = np.asarray(
            mn.spine_log_density(TERMS, jnp.asarray(ages), atom_at_boundary=False)
            - mn.non_spine_log_density(TERMS, jnp.asarray(ages))
        )
        weights = np.exp(log_ratio - log_ratio.max())
        expected = weights / weights.sum()
        n = 3000
        counts = np.zeros(len(ages))
        for seed in range(n):
            tree = simulate_contour_given_ages(LAM, MU, ages, T, seed, disasters=TWO)
            spine, _ = _ages(tree.records)
            counts[int(np.argmin(np.abs(np.asarray(ages) - spine[0])))] += 1
        result = stats.chisquare(counts, expected * n)
        assert float(result.pvalue) > 1e-3  # pyright: ignore[reportAttributeAccessIssue]

    def test_splitting_processes_store_disasters(self) -> None:
        result = simulate_survival_splitting(
            SplittingConfig(
                birth_rate=0.8,
                death_rate=1.0,
                terminal_time=T,
                n_particles=200,
                random_seed=2,
                disasters=TWO,
            )
        )
        assert {3.0, 6.0} <= set(result.level_times.tolist())
        assert result.conditioned_trajectories
        for trajectory in result.conditioned_trajectories:
            assert trajectory.process.disasters == TWO

    @pytest.mark.slow
    def test_splitting_population_matches_theory(self) -> None:
        # Given survival Z_T is geometric with parameter 1 / W(T).
        lam, mu = 0.8, 1.0
        terms = mn.nested_terms(jnp.array([lam]), jnp.array([mu]), jnp.array([T]), TWO)
        mean = math.exp(float(mn.log_nested_w_total(terms)))
        sizes = []
        for seed in range(400):
            result = simulate_survival_splitting(
                SplittingConfig(
                    birth_rate=lam,
                    death_rate=mu,
                    terminal_time=T,
                    n_particles=300,
                    random_seed=seed,
                    n_conditioned_trajectories=1,
                    max_restarts=1000,
                    disasters=TWO,
                )
            )
            process = result.conditioned_trajectories[0].process
            sizes.append(int(process.ages.size))
        z = np.asarray(sizes)
        assert abs(z.mean() - mean) < 4 * z.std() / math.sqrt(z.size)

    @pytest.mark.slow
    def test_age_samplers_match_theory(self) -> None:
        rng = np.random.default_rng(5)
        spine_ages, other_ages = [], []
        for _ in range(40):
            process = simulate_bdp_ages_given_size(LAM, MU, T, 50, rng, disasters=TWO)
            assert process.disasters == TWO
            spine_ages.extend(np.asarray(process.spine_ages).tolist())
            other_ages.extend(np.asarray(process.non_spine_ages).tolist())
        spine_arr = np.asarray(spine_ages, dtype=np.float64)
        continuous = spine_arr[~np.isclose(spine_arr, T)]
        assert _ks_against_theory(np.asarray(other_ages), spine=False) > 1e-3
        if continuous.size > 20:
            assert _ks_against_theory(continuous, spine=True) > 1e-3

    @pytest.mark.slow
    def test_population_sampler_uses_disaster_survival(self) -> None:
        rng = np.random.default_rng(1)
        n = 2000
        sizes = np.array(
            [
                int(
                    simulate_bdp_ages_from_distributions(
                        LAM, MU, T, rng, disasters=TWO
                    ).ages.size
                )
                for _ in range(n)
            ]
        )
        survival = 1.0 - float(
            calculate_extinction_pr(
                jnp.array([LAM]), jnp.array([MU]), jnp.array([T]), disasters=TWO
            )
        )
        se = math.sqrt(survival * (1 - survival) / n)
        assert abs(np.mean(sizes > 0) - survival) < 4 * se
        mean = math.exp(float(mn.log_nested_w_total(TERMS)))
        positive = sizes[sizes > 0]
        assert abs(positive.mean() - mean) < 4 * positive.std() / math.sqrt(
            positive.size
        )

    def test_fit_model_config_passes_disasters(self) -> None:
        process = simulate_birth_death(
            LAM, MU, T, random_seed=3, ensure_non_extinct=True, disasters=TWO
        )
        ages = np.asarray(process.ages)
        config = FitModelConfig(times=T, is_ordered=False, disasters=TWO)
        with_config = fit_single_model(np.asarray(ages), config)
        direct = fit_single_model(
            np.asarray(ages),
            FitModelConfig(
                times=T,
                is_ordered=False,
                model=BirthDeathModel.piecewise_constant(np.array([T])).with_disasters(
                    TWO
                ),
            ),
        )
        assert with_config is not None
        assert direct is not None
        assert with_config.params == pytest.approx(direct.params)
