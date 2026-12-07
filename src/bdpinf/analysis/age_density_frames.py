"""Tidy frames of time-varying rates and the age densities they induce."""

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from bdpinf.models.math_age_densities import (
    non_spine_age_log_density,
    spine_age_log_density,
)
from bdpinf.models.rate_functions import RateFunction

AgeKind = Literal["non_spine", "spine"]

BIRTH_LABEL = "λ (birth)"
DEATH_LABEL = "μ (death)"


def _default_ages(end_time: jax.Array, n: int = 400) -> jax.Array:
    return jnp.linspace(1e-3, end_time - 1e-3, n)


def rate_frame(
    label: str, birth: RateFunction, death: RateFunction, *, n: int = 301
) -> pd.DataFrame:
    """Both rates against calendar time (columns ``t``, ``rate``, ``kind``)."""
    t = jnp.linspace(0.0, birth.end_time, n)
    frame = pd.DataFrame(
        {
            "scenario": label,
            "t": np.tile(np.asarray(t), 2),
            "rate": np.concatenate([np.asarray(birth(t)), np.asarray(death(t))]),
            "kind": [BIRTH_LABEL] * n + [DEATH_LABEL] * n,
        }
    )
    # A rate singular at 0 (e.g. Weibull with shape < 1) is infinite there.
    return frame[np.isfinite(frame["rate"])].reset_index(drop=True)


def age_density_frame(
    label: str,
    birth: RateFunction,
    death: RateFunction,
    ages: jax.Array | None = None,
    *,
    which: AgeKind,
) -> pd.DataFrame:
    """Continuous age density (columns ``scenario``, ``age``, ``density``)."""
    ages = _default_ages(birth.end_time) if ages is None else ages
    log_density = (
        non_spine_age_log_density if which == "non_spine" else spine_age_log_density
    )
    return pd.DataFrame(
        {
            "scenario": label,
            "age": np.asarray(ages),
            "density": np.exp(np.asarray(log_density(ages, birth, death))),
        }
    )
