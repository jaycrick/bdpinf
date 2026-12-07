"""Parameter-consistency bands and their faceted chart for the validation notebooks."""

from collections.abc import Mapping, Sequence
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bdpinf.analysis.spike_detection import bootstrap_percentile_ci, seed_from_parts

_CONSISTENCY_STATS = ("mean", "median", "variance")


def _bootstrap_bounds(
    reps: NDArray[np.float64], statistic: str, bootstrap_samples: int, seed: int
) -> tuple[float, float]:
    summary = bootstrap_percentile_ci(
        reps, bootstrap_samples=bootstrap_samples, seed=seed, statistic=statistic
    )
    return summary["ci_lower"], summary["ci_upper"]


def compute_consistency_bands(
    summary_df: pd.DataFrame,
    results_df: pd.DataFrame,
    regime_configs: Sequence[Mapping[str, Any]],
    bootstrap_samples: int,
    seed: int,
    *,
    parameter_name: str,
    true_rate_key: str,
    x: str = "T",
) -> pd.DataFrame:
    """Compute tidy bootstrap CI bands for a parameter across regimes and T.

    Pure data preparation for :func:`plot_parameter_consistency`: for each
    regime and observation time ``T`` it bootstraps the 95% interval of the
    mean, median, and variance of the per-replicate estimates.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Per-regime/``T`` summary with ``regime``, ``T``,
        ``{parameter_name}_mean`` and ``{parameter_name}_var`` columns.
    results_df : pd.DataFrame
        Per-replicate results with ``regime``, ``T``, ``success`` and
        ``{parameter_name}_estimate`` columns.
    regime_configs : Sequence[Mapping[str, Any]]
        Regime definitions, each with a ``name`` and the ``true_rate_key``.
    bootstrap_samples : int
        Number of bootstrap resamples per statistic.
    seed : int
        Base seed; per-cell seeds are derived deterministically from it.
    parameter_name : str
        Parameter prefix (e.g. ``"birth"``) used to select columns.
    true_rate_key : str
        Key into each regime config giving the parameter's true value.
    x : str
        Column in both tables indexing the x-axis (default ``"T"``); the
        output column keeps this name.

    Returns
    -------
    pd.DataFrame
        Long-form table with columns ``regime``, ``T``, ``statistic`` (one of
        ``mean``/``median``/``variance``), ``estimate``, ``lower``, ``upper``,
        and ``true_value`` (NaN for ``variance``, which has no reference line).
    """
    regime_order = [regime_config["name"] for regime_config in regime_configs]
    regime_lookup = {cfg["name"]: cfg for cfg in regime_configs}

    rows: list[dict[str, Any]] = []
    for regime_name in regime_order:
        regime_summary = summary_df[summary_df["regime"] == regime_name].sort_values(x)
        regime_raw = results_df[
            (results_df["regime"] == regime_name) & (results_df["success"])
        ]
        true_value = float(regime_lookup[regime_name][true_rate_key])

        for _, summary_row in regime_summary.iterrows():
            t = float(summary_row[x])
            reps = regime_raw.loc[
                regime_raw[x] == t,
                f"{parameter_name}_estimate",
            ].to_numpy()
            reps = reps[np.isfinite(reps)]

            estimates = {
                "mean": float(summary_row[f"{parameter_name}_mean"]),
                "median": float(np.median(reps)) if reps.size else np.nan,
                "variance": float(summary_row[f"{parameter_name}_var"]),
            }
            bounds = {
                stat: _bootstrap_bounds(
                    reps,
                    stat,
                    bootstrap_samples,
                    seed_from_parts(
                        seed, "bootstrap", regime_name, parameter_name, t, stat
                    ),
                )
                for stat in _CONSISTENCY_STATS
            }

            true_values = {"mean": true_value, "median": true_value, "variance": np.nan}
            for stat in _CONSISTENCY_STATS:
                lower, upper = bounds[stat]
                rows.append(
                    {
                        "regime": regime_name,
                        x: t,
                        "statistic": stat,
                        "estimate": estimates[stat],
                        "lower": lower,
                        "upper": upper,
                        "true_value": true_values[stat],
                    },
                )

    return pd.DataFrame(
        rows,
        columns=[
            "regime",
            x,
            "statistic",
            "estimate",
            "lower",
            "upper",
            "true_value",
        ],
    )


def plot_parameter_consistency(
    summary_df: pd.DataFrame,
    results_df: pd.DataFrame,
    regime_configs: Sequence[Mapping[str, Any]],
    bootstrap_samples: int,
    seed: int,
    *,
    parameter_name: str,
    true_rate_key: str,
    title: str,
    x: str = "T",
    log_x: bool = True,
) -> alt.FacetChart:
    """Facet a parameter's consistency across regimes (rows) and statistics (cols).

    Each cell shows the estimate line (with a bootstrap 95% CI band) versus a
    log-scaled observation time ``T``; the true value is a dashed horizontal
    rule (omitted for variance). Statistics use independent y-scales, fitted
    to the data rather than anchored at zero.
    ``x`` names the column to plot on the x-axis (default ``T``); ``log_x``
    switches the log scale off.
    """
    bands = compute_consistency_bands(
        summary_df,
        results_df,
        regime_configs,
        bootstrap_samples,
        seed,
        parameter_name=parameter_name,
        true_rate_key=true_rate_key,
        x=x,
    )
    regime_order = [regime_config["name"] for regime_config in regime_configs]

    x_enc = alt.X(
        f"{x}:Q",
        scale=alt.Scale(type="log") if log_x else alt.Undefined,
        title=x,
    )
    color = alt.Color("regime:N", legend=None)

    ci_band = (
        alt.Chart()
        .mark_area(opacity=0.25)
        .encode(
            x=x_enc,
            y=alt.Y("lower:Q", title=None, scale=alt.Scale(zero=False)),
            y2="upper:Q",
            color=color,
        )
    )
    estimate_line = (
        alt.Chart()
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=x_enc,
            y=alt.Y("estimate:Q", title=None, scale=alt.Scale(zero=False)),
            color=color,
        )
    )
    true_rule = (
        alt.Chart()
        .transform_filter("isValid(datum.true_value)")
        .mark_rule(color="black", strokeDash=[4, 4])
        .encode(y="true_value:Q")
    )

    return (
        alt.layer(ci_band, estimate_line, true_rule, data=bands)
        .facet(
            column=alt.Column("statistic:N", sort=list(_CONSISTENCY_STATS), title=None),
            row=alt.Row("regime:N", sort=regime_order, title=None),
        )
        .resolve_scale(y="independent")
        .properties(title=title)
    )
