r"""Disasters: fixed times at which each individual alive dies with a probability.

A disaster at time $t_d$ with probability $p_d$ kills each individual alive at
$t_d$ independently with probability $p_d$ (a binomial catastrophe, or the mass
extinction event of Stadler 2011).
:class:`Disasters` is the type of :mod:`bdsurv`, so one object drives both the
simulators and the likelihood.

For one lineage a disaster is an atom of mass $m_d = -\ln\theta_d$,
$\theta_d = 1 - p_d$, in the cumulative death hazard $M$,
so $\Gamma = \Lambda - M$ jumps by $\ln\theta_d$.
Where the death rate is an integrand weight, the atom contributes the exact
Stieltjes integral, not $m_d$ times the integrand:

$$
I \mathrel{+}= \frac{p_d}{\theta_d}\,e^{-\Gamma(0, t_d^-]}, \qquad
L_\mu(s, T) \mathrel{+}= p_d\,e^{\Gamma(t_d^+, T]} \quad (s < t_d),
$$

equivalently $\mathcal W(t_d^+) = \theta_d\mathcal W(t_d^-) + p_d$
(see the section "Disasters" of ``docs/likelihoods.qmd``).

:class:`DeathWithDisasters` wraps a death rate so that its ``integral`` is $M$
with the atoms; its value is the continuous rate, and the disaster times are
among its breakpoints.
The quadrature backend uses it for every $\Gamma$ and $M$ and adds the atom
terms to $I$ itself (:func:`bdpinf.models.math_general.general_terms`);
the exact backend inserts a zero-length epoch per disaster
(:func:`bdpinf.models.math_nested.nested_terms`).
"""

import dataclasses
import math

import jax
import jax.numpy as jnp
from bdsurv.disasters import Disasters

from bdpinf.models.rate_functions import RateFunction
from bdpinf.models.validation import is_concrete

__all__ = [
    "DeathWithDisasters",
    "Disasters",
    "active_disasters",
    "disaster_arrays",
    "log_survival_through",
]


def active_disasters(
    disasters: object, end_time: object | None = None
) -> Disasters | None:
    """Return ``disasters``, or ``None`` when there are none.

    Parameters
    ----------
    disasters : object
        The disasters (a :class:`Disasters`), or ``None``.
    end_time : object | None
        The observation time $T$; when concrete, every disaster must be before it.

    Raises
    ------
    TypeError
        If ``disasters`` is not a :class:`Disasters` or ``None``.
    ValueError
        If a disaster is at or after a concrete ``end_time``.

    """
    if disasters is None:
        return None
    if not isinstance(disasters, Disasters):
        msg = f"disasters must be a Disasters or None, got {type(disasters).__name__}"
        raise TypeError(msg)
    if not len(disasters):
        return None
    if end_time is not None and is_concrete(end_time):
        disasters.check_before(float(jnp.asarray(end_time)))
    return disasters


def disaster_arrays(disasters: Disasters) -> tuple[jax.Array, jax.Array]:
    r"""Return the times and $\ln\theta_d = \ln(1 - p_d)$ as float64 arrays."""
    times = jnp.asarray(disasters.times, dtype=jnp.float64)
    log_theta = jnp.asarray(
        [math.log1p(-p) for p in disasters.probabilities], dtype=jnp.float64
    )
    return times, log_theta


def log_survival_through(disasters: Disasters, s: jax.Array, e: jax.Array) -> jax.Array:
    r"""Return $\sum \ln\theta_d$ over the disasters with $s < t_d \le e$."""
    times, log_theta = disaster_arrays(disasters)
    s = jnp.asarray(s, dtype=jnp.float64)
    e = jnp.asarray(e, dtype=jnp.float64)
    inside = (times > s[..., None]) & (times <= e[..., None])
    return jnp.sum(jnp.where(inside, log_theta, 0.0), axis=-1)


@dataclasses.dataclass(frozen=True)
class DeathWithDisasters:
    r"""A death rate whose integral includes the disaster atoms.

    ``integral(s, e)`` is $M(s, e] = \int_s^e \mu + \sum_{s < t_d \le e} m_d$;
    the value at ``t`` is the continuous rate $\mu(t)$, and ``breakpoints``
    add the disaster times to those of the base rate.

    Parameters
    ----------
    base : RateFunction
        The continuous death rate.
    disasters : Disasters
        The disasters, all before the end time of ``base``.

    """

    base: RateFunction
    disasters: Disasters

    @property
    def end_time(self) -> jax.Array:
        """Observation time $T$."""
        return self.base.end_time

    @property
    def breakpoints(self) -> jax.Array:
        """The base breakpoints and the disaster times, sorted."""
        times, _ = disaster_arrays(self.disasters)
        return jnp.sort(jnp.concatenate([self.base.breakpoints, times]))

    def __call__(self, t: jax.Array) -> jax.Array:
        """Evaluate the continuous death rate at ``t``."""
        return self.base(t)

    def integral(self, s: jax.Array, e: jax.Array) -> jax.Array:
        r"""$M(s, e]$ with the atoms of the disasters in $(s, e]$."""
        return self.base.integral(s, e) - log_survival_through(self.disasters, s, e)


jax.tree_util.register_dataclass(
    DeathWithDisasters, data_fields=["base"], meta_fields=["disasters"]
)
