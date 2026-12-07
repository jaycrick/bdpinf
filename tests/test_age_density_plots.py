"""Test the rates-above-age-density panel builders."""

import altair as alt
import jax.numpy as jnp
import pytest

from bdpinf._docs_plotting.age_density_plots import (
    scenario_panel,
    scenario_row,
)
from bdpinf.models.rate_functions import PiecewiseConstantRate, PiecewiseLinearRate

_T = 3.0
_BIRTH = PiecewiseLinearRate.continuous(jnp.array([0.4, 1.6]), jnp.array([_T]))
_DEATH = PiecewiseConstantRate.constant(0.7, _T)


class TestCharts:
    @pytest.mark.parametrize("primary", ["non_spine", "spine"])
    @pytest.mark.parametrize("show_secondary", [True, False])
    def test_panel_serialises(self, primary: str, show_secondary: bool) -> None:
        chart = scenario_panel(
            "s",
            _BIRTH,
            _DEATH,
            y_max=1.0,
            r_max=2.0,
            primary=primary,  # pyright: ignore[reportArgumentType]
            show_secondary=show_secondary,
        )
        assert isinstance(chart, alt.VConcatChart)
        assert chart.to_dict()

    def test_row_has_one_panel_per_scenario(self) -> None:
        row = scenario_row({"a": (_BIRTH, _DEATH), "b": (_DEATH, _DEATH)})
        assert isinstance(row, alt.HConcatChart)
        assert len(row.hconcat) == 2
        assert row.to_dict()
