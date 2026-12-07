"""Tests for the likelihood-profile and likelihood-surface charts."""

from pathlib import Path

import numpy as np
import pytest

from bdpinf._docs_plotting import save_chart
from bdpinf._docs_plotting.likelihood_plots import (
    likelihood_surface_chart,
    profile_likelihood_chart,
)
from bdpinf.inference import (
    AgeData,
    BirthDeathModel,
    FitResult,
    fit,
    likelihood_surface,
    profile_likelihood_curve,
)


@pytest.fixture(scope="module")
def fitted() -> tuple[AgeData, FitResult]:
    """Return a tiny single-epoch dataset and its fit."""
    data = AgeData.from_groups([np.linspace(0.5, 8.0, 12)], 9.0)
    return data, fit(data, BirthDeathModel.piecewise_constant([9.0]))


class TestLikelihoodCharts:
    """Test the profile-likelihood and likelihood-surface charts."""

    def test_profile_chart_layers_and_save(
        self, fitted: tuple[AgeData, FitResult], tmp_path: Path
    ) -> None:
        data, result = fitted
        curve = profile_likelihood_curve(result, data, "birth.v0", n_points=5)
        chart = profile_likelihood_chart(curve)

        spec = chart.to_dict()
        assert len(spec["layer"]) == 3
        assert spec["layer"][0]["encoding"]["x"]["field"] == "value"
        assert spec["layer"][1]["mark"]["type"] == "rule"
        assert spec["title"] == "Profile likelihood: birth.v0"
        save_chart(chart, "profile", output_dir=tmp_path)
        assert (tmp_path / "profile.pdf").exists()

    def test_profile_chart_deviance(self, fitted: tuple[AgeData, FitResult]) -> None:
        data, result = fitted
        curve = profile_likelihood_curve(result, data, "birth.v0", n_points=5)
        spec = profile_likelihood_chart(curve, deviance=True).to_dict()
        assert spec["layer"][0]["encoding"]["y"]["field"] == "Deviance"

    def test_surface_chart_and_save(
        self, fitted: tuple[AgeData, FitResult], tmp_path: Path
    ) -> None:
        data, result = fitted
        surface = likelihood_surface(
            result,
            data,
            "birth.v0",
            "death.v0",
            x_values=np.linspace(0.3, 1.2, 4),
            y_values=np.linspace(0.1, 1.0, 3),
        )
        chart = likelihood_surface_chart(surface)

        spec = chart.to_dict()
        assert spec["layer"][0]["mark"]["type"] == "rect"
        assert spec["layer"][0]["encoding"]["color"]["field"] == "drop"
        save_chart(chart, "surface", output_dir=tmp_path)
        assert (tmp_path / "surface.pdf").exists()
