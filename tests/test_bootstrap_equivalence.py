"""Check scipy's percentile bootstrap against the resampling loop it replaced."""

import numpy as np
import pytest

from bdpinf.analysis import bootstrap_percentile_ci

_N_RESAMPLES = 20_000
_STATISTICS = {
    "mean": np.mean,
    "median": np.median,
    "variance": lambda a: np.var(a, ddof=1),
}


def _loop_interval(sample: np.ndarray, statistic: str, seed: int) -> np.ndarray:
    """Percentile interval from an explicit loop of resamples with replacement."""
    rng = np.random.default_rng(seed)
    func = _STATISTICS[statistic]
    boot = np.array(
        [
            func(rng.choice(sample, size=sample.size, replace=True))
            for _ in range(_N_RESAMPLES)
        ]
    )
    return np.percentile(boot, [2.5, 97.5])


class TestBootstrapEquivalence:
    """Test bootstrap_percentile_ci agrees with a hand-written percentile bootstrap."""

    @pytest.mark.parametrize("statistic", ["mean", "median", "variance"])
    def test_interval_agrees_within_monte_carlo_error(self, statistic: str) -> None:
        sample = np.random.default_rng(1).lognormal(0.0, 0.6, size=40)
        loop_low, loop_high = _loop_interval(sample, statistic, seed=10)

        result = bootstrap_percentile_ci(
            sample, bootstrap_samples=_N_RESAMPLES, seed=99, statistic=statistic
        )

        # Each end point carries Monte Carlo error of about 1% of the interval
        # width at 20,000 resamples; allow 3%.
        tol = 0.03 * (loop_high - loop_low)
        assert result["ci_lower"] == pytest.approx(loop_low, abs=tol)
        assert result["ci_upper"] == pytest.approx(loop_high, abs=tol)
        assert result["estimate"] == pytest.approx(_STATISTICS[statistic](sample))

    def test_degenerate_samples(self) -> None:
        single = bootstrap_percentile_ci(
            [2.0], bootstrap_samples=50, seed=1, statistic="mean"
        )
        assert single["ci_lower"] == single["ci_upper"] == 2.0
        variance = bootstrap_percentile_ci(
            [2.0], bootstrap_samples=50, seed=1, statistic="variance"
        )
        assert np.isnan(variance["ci_lower"])
        empty = bootstrap_percentile_ci(
            [np.nan], bootstrap_samples=50, seed=1, statistic="median"
        )
        assert np.isnan(empty["estimate"])

    def test_unknown_statistic_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported statistic"):
            bootstrap_percentile_ci(
                [1.0, 2.0], bootstrap_samples=10, seed=1, statistic="mode"
            )
