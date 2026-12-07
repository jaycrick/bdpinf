"""Charts of profile likelihoods and two-parameter likelihood surfaces.

:func:`profile_likelihood_chart` draws a
:class:`~bdpinf.inference.fitting.ProfileCurve` with its confidence threshold
and estimate.
:func:`likelihood_surface_chart` draws a
:class:`~bdpinf.inference.fitting.LikelihoodSurface` as a heatmap.
Both return Altair charts to pass to
:func:`~bdpinf._docs_plotting.altair_theme.save_chart`.
"""

import altair as alt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bdpinf._docs_plotting.altair_theme import DIVERGING_RDBU, PTOLQUAL
from bdpinf.inference.fitting import LikelihoodSurface, ProfileCurve

__all__ = ["likelihood_surface_chart", "profile_likelihood_chart"]


def profile_likelihood_chart(
    curve: ProfileCurve,
    *,
    title: str | None = None,
    deviance: bool = False,
) -> alt.LayerChart:
    """Line chart of a profile likelihood with its threshold and the estimate.

    Parameters
    ----------
    curve : ProfileCurve
        Output of :func:`~bdpinf.inference.fitting.profile_likelihood_curve`.
    title : str | None
        Chart title (default: ``Profile likelihood: <name>``).
    deviance : bool
        Plot the deviance ``2 * (max - loglik)`` instead of the log-likelihood;
        the threshold is then the chi-squared quantile and the curve is
        U-shaped.
    """
    y_title = "Deviance" if deviance else "Log-likelihood"
    if deviance:
        y = 2.0 * (curve.max_log_likelihood - curve.log_likelihoods)
        level = 2.0 * (curve.max_log_likelihood - curve.threshold)
    else:
        y = curve.log_likelihoods
        level = curve.threshold
    frame = pd.DataFrame({"value": curve.values, y_title: y})
    frame = frame[np.isfinite(frame[y_title])]
    line = (
        alt.Chart(frame)
        .mark_line(
            point=alt.OverlayMarkDef(size=25, color=PTOLQUAL[0]),
            strokeWidth=2,
            color=PTOLQUAL[0],
        )
        .encode(
            x=alt.X("value:Q", title=curve.name, scale=alt.Scale(zero=False)),
            y=alt.Y(f"{y_title}:Q", title=y_title, scale=alt.Scale(zero=False)),
        )
    )
    threshold = (
        alt.Chart(pd.DataFrame({"y": [level]}))
        .mark_rule(color=PTOLQUAL[1], strokeDash=[4, 4])
        .encode(y=alt.Y("y:Q", title=y_title))
    )
    mle = (
        alt.Chart(pd.DataFrame({"x": [curve.mle]}))
        .mark_rule(color="black", strokeDash=[2, 2])
        .encode(x=alt.X("x:Q", title=curve.name))
    )
    return alt.layer(line, threshold, mle).properties(
        title=title or f"Profile likelihood: {curve.name}"
    )


def _edges(centres: NDArray[np.float64]) -> NDArray[np.float64]:
    """Cell edges around grid centres (extrapolated half-steps at the ends)."""
    if len(centres) == 1:
        return np.array([centres[0] - 0.5, centres[0] + 0.5])
    mid = (centres[1:] + centres[:-1]) / 2.0
    return np.concatenate(
        [
            [centres[0] - (mid[0] - centres[0])],
            mid,
            [centres[-1] + (centres[-1] - mid[-1])],
        ]
    )


def likelihood_surface_chart(
    surface: LikelihoodSurface,
    *,
    title: str | None = None,
    max_drop: float = 10.0,
    width: int = 360,
    height: int = 300,
) -> alt.LayerChart:
    """Heatmap of the log-likelihood drop from the maximum over two parameters.

    Colour is ``log-likelihood - max`` on a sequential scale clipped at
    ``-max_drop`` so the region near the optimum stays visible; cells with an
    invalid (``-inf``) likelihood are left blank.
    A point marks the fitted values.

    Parameters
    ----------
    surface : LikelihoodSurface
        Output of :func:`~bdpinf.inference.fitting.likelihood_surface`.
    title : str | None
        Chart title (default names the two parameters).
    max_drop : float
        Lower end of the colour scale, in log-likelihood units.
    width, height : int
        Chart dimensions in pixels.
    """
    xe, ye = _edges(surface.x_values), _edges(surface.y_values)
    rows = [
        {
            "x0": xe[j],
            "x1": xe[j + 1],
            "y0": ye[i],
            "y1": ye[i + 1],
            "drop": surface.log_likelihoods[i, j] - surface.max_log_likelihood,
        }
        for i in range(len(surface.y_values))
        for j in range(len(surface.x_values))
        if np.isfinite(surface.log_likelihoods[i, j])
    ]
    frame = pd.DataFrame(rows, columns=["x0", "x1", "y0", "y1", "drop"])
    cells = (
        alt.Chart(frame)
        .mark_rect()
        .encode(
            x=alt.X("x0:Q", title=surface.x_name, scale=alt.Scale(zero=False)),
            x2="x1:Q",
            y=alt.Y("y0:Q", title=surface.y_name, scale=alt.Scale(zero=False)),
            y2="y1:Q",
            color=alt.Color(
                "drop:Q",
                title="Log-likelihood drop",
                # Blue half of the house diverging palette: white far from the
                # optimum, dark blue at it.
                scale=alt.Scale(
                    domain=[-abs(max_drop), 0.0],
                    range=DIVERGING_RDBU[4::-1],
                    clamp=True,
                ),
            ),
        )
    )
    mle = (
        alt.Chart(pd.DataFrame({"x": [surface.x_mle], "y": [surface.y_mle]}))
        .mark_point(color="black", shape="cross", size=80)
        .encode(x="x:Q", y="y:Q")
    )
    return alt.layer(cells, mle).properties(
        title=title or f"Likelihood surface: {surface.x_name} and {surface.y_name}",
        width=width,
        height=height,
    )
