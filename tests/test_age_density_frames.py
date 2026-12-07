"""Test the rate and age-density frames."""

import jax.numpy as jnp
import numpy as np
import pytest

from bdpinf.analysis import age_density_frame, rate_frame
from bdpinf.models.rate_functions import PiecewiseConstantRate, PiecewiseLinearRate

_T = 3.0
_BIRTH = PiecewiseLinearRate.continuous(jnp.array([0.4, 1.6]), jnp.array([_T]))
_DEATH = PiecewiseConstantRate.constant(0.7, _T)


class TestAgeDensityFrames:
    """Test the tidy rate and age-density frames."""

    def test_rate_frame_columns_and_length(self) -> None:
        frame = rate_frame("s", _BIRTH, _DEATH, n=50)
        assert list(frame.columns) == ["scenario", "t", "rate", "kind"]
        assert len(frame) == 100
        assert set(frame["kind"]) == {"λ (birth)", "μ (death)"}

    @pytest.mark.parametrize("which", ["non_spine", "spine"])
    def test_density_frame_columns(self, which: str) -> None:
        frame = age_density_frame("s", _BIRTH, _DEATH, which=which)  # pyright: ignore[reportArgumentType]
        assert list(frame.columns) == ["scenario", "age", "density"]
        assert np.all(np.isfinite(frame["density"]))

    def test_non_spine_frame_integrates_to_one(self) -> None:
        ages = jnp.linspace(0.0, _T, 20001)
        frame = age_density_frame("s", _BIRTH, _DEATH, ages, which="non_spine")
        assert np.trapezoid(frame["density"], frame["age"]) == pytest.approx(
            1.0, abs=1e-5
        )
