"""Models package for birth-death process analysis.

This package contains the core model definitions and mathematical functions
for birth-death process modeling of individual data.
"""

from .disasters import Disasters
from .math_age_densities import (
    log_nested_w_general,
    non_spine_age_cdf,
    non_spine_age_log_density,
    random_individual_cdf,
    spine_age_cdf,
    spine_age_log_atom,
    spine_age_log_density,
)
from .math_populations import (
    calculate_populations_log_lik,
    calculate_populations_log_pmf,
)
from .rate_functions import (
    LogisticRate,
    LogLogisticRate,
    LomaxRate,
    PiecewiseConstantRate,
    PiecewiseCubicRate,
    PiecewiseExponentialRate,
    PiecewiseLinearRate,
    PiecewiseQuadraticRate,
    PiecewiseRate,
    PowerRate,
    RateFunction,
    SinusoidalRate,
)

__all__ = [
    "Disasters",
    "LogLogisticRate",
    "LogisticRate",
    "LomaxRate",
    "PiecewiseConstantRate",
    "PiecewiseCubicRate",
    "PiecewiseExponentialRate",
    "PiecewiseLinearRate",
    "PiecewiseQuadraticRate",
    "PiecewiseRate",
    "PowerRate",
    "RateFunction",
    "SinusoidalRate",
    "calculate_populations_log_lik",
    "calculate_populations_log_pmf",
    "log_nested_w_general",
    "non_spine_age_cdf",
    "non_spine_age_log_density",
    "random_individual_cdf",
    "spine_age_cdf",
    "spine_age_log_atom",
    "spine_age_log_density",
]
