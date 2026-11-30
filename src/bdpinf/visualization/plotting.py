"""Visualization functions for birth-death process analysis.

This module contains plotting and visualization utilities for birth-death
process models and their results.

"""

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bdpinf.inference.fitting import FitResult
from bdpinf.visualization.altair_theme import PTOLQUAL, save_chart

logger = logging.getLogger(__name__)

_CONSISTENCY_STATS = ("mean", "median", "variance")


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
    from bdpinf.analysis.spike_detection import seed_from_parts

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
            if reps.size == 0:
                bounds = dict.fromkeys(_CONSISTENCY_STATS, (np.nan, np.nan))
            else:
                # Draw mean, then median, then variance resamples from the same
                # generator (this ordering fixes the golden bootstrap values).
                rng_bs = np.random.default_rng(
                    seed_from_parts(seed, "bootstrap", regime_name, parameter_name, t),
                )
                boot = {
                    "mean": np.array(
                        [
                            np.mean(rng_bs.choice(reps, size=reps.size, replace=True))
                            for _ in range(int(bootstrap_samples))
                        ],
                    ),
                    "median": np.array(
                        [
                            np.median(rng_bs.choice(reps, size=reps.size, replace=True))
                            for _ in range(int(bootstrap_samples))
                        ],
                    ),
                    "variance": np.array(
                        [
                            np.var(
                                rng_bs.choice(reps, size=reps.size, replace=True),
                                ddof=1,
                            )
                            for _ in range(int(bootstrap_samples))
                        ],
                    ),
                }
                bounds = {
                    stat: (
                        float(np.percentile(boot[stat], 2.5)),
                        float(np.percentile(boot[stat], 97.5)),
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


def convergence_chart(
    ll_history: Sequence[float], *, title: str | alt.TitleParams
) -> alt.Chart:
    """Line chart of log-likelihood versus iteration for an optimizer trace.

    Parameters
    ----------
    ll_history : Sequence[float]
        Per-iteration log-likelihood values (already negated from the NLL).
    title : str
        Figure title.
    """
    iterations = list(range(1, len(ll_history) + 1))
    frame = pd.DataFrame({"Iteration": iterations, "Log-likelihood": list(ll_history)})
    return (
        alt.Chart(frame)
        .mark_line(
            point=alt.OverlayMarkDef(size=30, color=PTOLQUAL[2]),
            strokeWidth=2,
            color=PTOLQUAL[2],
        )
        .encode(
            x=alt.X("Iteration:Q", title="Iteration", axis=alt.Axis(format="d")),
            # Log-likelihood is meaningful relative to itself, not to zero, so
            # fit the axis to the data range instead of stretching down to 0.
            y=alt.Y(
                "Log-likelihood:Q",
                title="Log-likelihood",
                scale=alt.Scale(zero=False),
            ),
        )
        .properties(title=title)
    )


def save_multi_epoch_convergence_figure(
    case_name: str,
    result: FitResult,
    output_slug: str,
    figures_dir: Path | None = None,
) -> None:
    """Save the log-likelihood convergence trace for one multi-epoch fit.

    A fit that did not converge is plotted too, with a "Not converged"
    subtitle; only a fit with an empty history is skipped.

    Parameters
    ----------
    case_name : str
        Human-readable label used in the figure title.
    result : FitResult
        Fit result as returned by :func:`~bdpinf.inference.fit`.
    output_slug : str
        Filename stem passed to ``save_chart``.
    figures_dir : Path | None
        Directory for saved figures. Defaults to the project-root ``figures/``
        directory via :func:`save_chart`.

    """
    nll_history = result.nll_history
    if not nll_history:
        return

    ll_history = [-value for value in nll_history]
    title = f"{case_name}: Log-likelihood Convergence"
    if not result.success:
        title = alt.TitleParams(title, subtitle="Not converged")
    chart = convergence_chart(ll_history, title=title)
    save_chart(
        chart,
        output_slug,
        width=397,
        height=300,
        output_dir=figures_dir,
    )


def save_multi_epoch_birth_time_figure(
    case_name: str,
    result: FitResult,
    epochs: list[Any],
    birth_years: NDArray[np.float64],
    times: NDArray[np.float64],
    *,
    output_slug: str,
    figures_dir: Path | None = None,
    title: str | None = None,
    x_title: str = "Birth year",
) -> None:
    """Save observed-vs-fitted birth-time histogram with density overlay.

    Parameters
    ----------
    case_name : str
        Human-readable label used in the default figure title.
    result : FitResult
        Fit result as returned by :func:`~bdpinf.inference.fit`.
    epochs : list[Any]
        List of ``(start, end, label)`` epoch tuples.
    birth_years : NDArray[np.float64]
        Observed creation years.
    times : NDArray[np.float64]
        Epoch boundary times as a 1-D float64 array.
    output_slug : str
        Filename stem passed to ``save_chart``.
    figures_dir : Path | None
        Directory for saved figures. Defaults to the project-root ``figures/``
        directory via :func:`save_chart`.
    title : str | None
        Figure title. Defaults to ``f"{case_name}: Observed vs Fitted Birth Times"``.
    x_title : str
        X-axis title. Default ``"Birth year"``.

    """
    from bdpinf.inference.likelihood import (
        calculate_unknown_spine_mixture_age_density_rates,
    )
    from bdpinf.visualization.age_fit_plot import (
        creation_year_fit_chart,
    )

    if not result.success:
        return

    observed_birth_years = np.asarray(birth_years, dtype=float)
    if observed_birth_years.size == 0:
        return

    start_year = float(epochs[0][0])
    plot_end_year = float(epochs[-1][0])
    birth_year_grid = np.linspace(start_year, plot_end_year, 200)
    birth_time_grid = birth_year_grid - start_year

    density_values: np.ndarray | None = None
    try:
        density_values = np.asarray(
            calculate_unknown_spine_mixture_age_density_rates(
                result.birth,
                result.death,
                float(times[-1]) - np.asarray(birth_time_grid, dtype=np.float64),
                len(observed_birth_years),
            ),
            dtype=np.float64,
        )
    except (ValueError, FloatingPointError) as exc:  # overlay is optional
        logger.warning(
            "Could not generate theoretical overlay for %s: %s", case_name, exc
        )
        density_values = None

    chart = creation_year_fit_chart(
        observed_birth_years,
        birth_year_grid if density_values is not None else None,
        density_values,
        title=title or f"{case_name}: Observed vs Fitted Birth Times",
        nbins=50,
        x_title=x_title,
        observed_label="Observed Birth Years",
        density_label="Fitted Birth-Time Distribution",
    )
    save_chart(
        chart,
        output_slug,
        width=397,
        height=300,
        output_dir=figures_dir,
    )


def _rate_axis_config(values: NDArray[np.float64], *, log_scale: bool) -> alt.Axis:
    """Build the rate-axis config: always gridded, power-of-10 ticks if log.

    Plain Vega-Lite log-scale ticks tend to overlap or land at odd non-decade
    values once the scale spans more than ~2 orders of magnitude (half-life
    panels routinely do). Restricting ``values`` to exact powers of 10
    spanning the data keeps labels legible and gives one gridline per decade;
    linear panels get a plain gridded axis (no explicit ``values``).
    """
    if not log_scale:
        return alt.Axis(grid=True)

    positive = values[np.isfinite(values) & (values > 0)]
    if positive.size == 0:
        return alt.Axis(grid=True)
    lo_exp = int(np.floor(np.log10(positive.min())))
    hi_exp = int(np.ceil(np.log10(positive.max())))
    tick_values = [10.0**exp for exp in range(lo_exp, hi_exp + 1)]
    return alt.Axis(values=tick_values, grid=True)


def rate_ci_panel(  # noqa: PLR0913  # public entry point: documented keyword options
    frame: pd.DataFrame,
    category_col: str,
    rate_col: str,
    lower_col: str,
    upper_col: str,
    *,
    color: "str | alt.Color",
    title: str = "",
    rate_title: str = "",
    category_title: str = "",
    orient: str = "h",
    offset: "alt.XOffset | None" = None,
    log_scale: bool = False,
    width: int = 380,
    height: int = 320,
) -> alt.LayerChart:
    """Dot-and-whisker panel showing an MLE with a 95% CI error bar.

    Parameters
    ----------
    frame : pd.DataFrame
        Must contain columns named ``category_col``, ``rate_col``,
        ``lower_col``, and ``upper_col``.  NaN in the lower/upper columns
        suppresses the whisker for that row.
    category_col : str
        Column name for the grouping axis (e.g. ``"Subset"``, ``"Period"``).
    rate_col : str
        Column name for the MLE dot position.
    lower_col, upper_col : str
        Column names for the CI lower and upper bounds.
    color : str | alt.Color
        Fixed hex/name string for single-colour charts; ``alt.Color(...)``
        for data-driven colouring (e.g. grouped panels).
    title : str
        Panel title.
    rate_title : str
        Axis title on the rate (quantitative) axis.
    category_title : str
        Axis title on the category axis.
    orient : str
        ``"h"`` places categories on the y-axis (horizontal dot plot);
        ``"v"`` places them on the x-axis (vertical dot plot).
    offset : alt.XOffset | None
        Pass ``alt.XOffset("Col:N")`` for side-by-side grouped layouts.
    log_scale : bool
        When ``True``, place the rate axis on a log scale.  Use for death
        rates, which span several orders of magnitude across epochs.
    width, height : int
        Chart dimensions in pixels.

    """
    _c: dict[str, Any] = {"color": color} if isinstance(color, str) else {}
    base_enc: dict[str, Any] = {}
    if not isinstance(color, str):
        base_enc["color"] = color
    if offset is not None:
        base_enc["xOffset"] = offset

    _rate_scale = alt.Scale(type="log") if log_scale else alt.Undefined
    _rate_values = pd.concat(
        [frame[rate_col], frame[lower_col], frame[upper_col]]
    ).to_numpy(dtype=float)
    _rate_axis = _rate_axis_config(_rate_values, log_scale=log_scale)

    if orient == "h":
        base_enc["y"] = alt.Y(f"{category_col}:N", sort=None, title=category_title)
        base = alt.Chart(frame).encode(**base_enc)
        points = base.mark_point(filled=True, **_c).encode(
            x=alt.X(
                f"{rate_col}:Q", title=rate_title, scale=_rate_scale, axis=_rate_axis
            )
        )
        rule = base.mark_rule(strokeWidth=1, **_c).encode(
            x=alt.X(
                f"{lower_col}:Q", title=rate_title, scale=_rate_scale, axis=_rate_axis
            ),
            x2=f"{upper_col}:Q",
        )
    else:
        base_enc["x"] = alt.X(f"{category_col}:N", sort=None, title=category_title)
        base = alt.Chart(frame).encode(**base_enc)
        points = base.mark_point(filled=True, **_c).encode(
            y=alt.Y(
                f"{rate_col}:Q", title=rate_title, scale=_rate_scale, axis=_rate_axis
            )
        )
        rule = base.mark_rule(strokeWidth=1, **_c).encode(
            y=alt.Y(
                f"{lower_col}:Q", title=rate_title, scale=_rate_scale, axis=_rate_axis
            ),
            y2=f"{upper_col}:Q",
        )

    return (points + rule).properties(title=title, width=width, height=height)


def save_multi_epoch_fit_figure(
    case_name: str,
    result: FitResult,
    epochs: list[Any],
    output_slug: str,
    figures_dir: Path | None = None,
) -> None:
    """Save a compact birth/death rate bar chart for one multi-epoch fit.

    Parameters
    ----------
    case_name : str
        Human-readable label used in the figure title.
    result : FitResult
        Fit result as returned by :func:`~bdpinf.inference.fit`.
    epochs : list[Any]
        List of ``(start, end, label)`` epoch tuples used to label bars.
    output_slug : str
        Filename stem passed to ``save_chart``.
    figures_dir : Path | None
        Directory for saved figures. Defaults to the project-root ``figures/``
        directory via :func:`save_chart`.

    """
    if not result.success:
        return

    birth_rates = np.asarray(result.birth_values, dtype=float)
    death_rates = np.asarray(result.death_values, dtype=float)
    epoch_labels = [f"{start}-{end}" for start, end, _ in epochs]

    def _rate_panel(rates: np.ndarray, color: str, subtitle: str) -> alt.LayerChart:
        frame = pd.DataFrame({"Epoch": epoch_labels, "Rate": rates.astype(float)})
        base = alt.Chart(frame).encode(
            # sort=None keeps epochs in chronological (input) order, not alphabetical.
            x=alt.X("Epoch:N", title="Epoch", sort=None),
            y=alt.Y("Rate:Q", title="Rate", axis=alt.Axis(format=".6f")),
        )
        bars = base.mark_bar(color=color)
        labels = base.mark_text(dy=-5, baseline="bottom").encode(
            text=alt.Text("Rate:Q", format=".6f"),
        )
        return (bars + labels).properties(title=subtitle, width=360, height=300)

    chart = alt.hconcat(
        _rate_panel(birth_rates, PTOLQUAL[0], f"{case_name}: Birth Rates (λ)"),
        _rate_panel(death_rates, PTOLQUAL[1], f"{case_name}: Death Rates (μ)"),
    ).properties(title=f"{case_name}: Multi-epoch Birth/Death Rates")
    save_chart(
        chart,
        output_slug,
        output_dir=figures_dir,
    )
