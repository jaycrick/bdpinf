r"""Epoch-wise terms of the nested integral $\mathcal W$ for any pair of rate functions.

This is the general-rate counterpart of :mod:`bdpinf.models.math_nested`.
Between the breakpoints of the birth and death rates the integrands are smooth,
so the segment integrals

$$
J_\mu = \int \mu(t)\,e^{-\Gamma(0,t]}\,dt, \qquad
J_\lambda = \int \lambda(t)\,e^{-\Gamma(0,t]}\,dt
$$

are evaluated by Gauss-Legendre quadrature once per segment
(:func:`general_terms`), accumulated with ``cumlogsumexp``
and then reused for every age, which needs only two short quadratures:
one on the part of its segment before $s = T - a$ (for $\mathcal W(s)$)
and one on the part after (for the spine tail $L_\mu(s, T)$).
Everything is in log space and subtraction-free,
so the same relations as in :mod:`bdpinf.models.math_nested` hold:

- $\mathcal W(b) = e^{\Gamma(0,b]}\,(1 + I(b))$, $I(b) = \int_0^b \mu e^{-\Gamma(0,t]}$;
- $\mathcal W(T) - 1 = e^{\Gamma(0,T]} L(T)$,
  $L(T) = \int_0^T \lambda e^{-\Gamma(0,t]}$;
- non-spine age:
  $f(a) = \lambda(T-a)\,\mathcal W(T-a)\,e^{-M(T-a,T]} / (\mathcal W(T) - 1)$;
- spine age: $f^*(a) = \lambda(T-a)\,e^{-\Lambda(T-a,T]}\,L_\mu(T-a,T)$,
  with atom $\Pr(A^*=T) = \mathcal W(T)\,e^{-\Lambda(0,T]}$.

:func:`terms_for` picks the exact epoch-wise backend for piecewise-constant
rates on shared epochs and quadrature otherwise,
and the density functions here accept either kind of terms.

The quadrature is spectrally accurate while the exponent
$\Gamma$ varies by at most a few tens within a segment.
For extreme rates (a rate times its segment length in the hundreds or more)
a single panel of Gauss-Legendre nodes cannot resolve the integrand;
the exact backend has no such limit, which is one reason piecewise-constant
rates keep their own path.

Disasters (:mod:`bdpinf.models.disasters`) wrap the death rate in
:class:`~bdpinf.models.disasters.DeathWithDisasters`, whose integral is $M$
with the atoms, so every $\Gamma$ and $M$ here includes them;
each disaster also gets a zero-length segment whose $\mu$-integral is the atom
$(p_d/\theta_d)\,e^{-\Gamma(0,t_d^-]}$.
No age is looked up in such a segment, and the spine tail
$L_\mu(s,T) = e^{\Gamma(0,T]}\int_s^T \mu\,e^{-\Gamma(0,t]}$ picks the atom up
through the later-segment sum.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from bdpinf.models import math_nested
from bdpinf.models.disasters import (
    DeathWithDisasters,
    Disasters,
    active_disasters,
    disaster_arrays,
)
from bdpinf.models.math_nested import (
    LOG_ZERO,
    NestedTerms,
    log_or_floor,
    restore_neg_inf,
)
from bdpinf.models.rate_functions import PiecewiseConstantRate, RateFunction

__all__ = [
    "DEFAULT_NODES",
    "AgeTerms",
    "GeneralTerms",
    "age_log_densities",
    "general_terms",
    "log_cdf_kernels",
    "log_nested_w",
    "non_spine_log_density",
    "non_spine_log_density_and_spine_ratio",
    "spine_log_atom",
    "spine_log_density",
    "terms_for",
]

DEFAULT_NODES = 32


class GeneralTerms(NamedTuple):
    """Segment-wise precomputation for arbitrary rate functions.

    The fields ``gamma_total``, ``log_i_total``, ``log_l_total`` and
    ``lam_total`` mean the same as in :class:`NestedTerms`, so the
    population-level functions of :mod:`bdpinf.models.math_nested`
    (``log_nested_w_total``, ``log_extinction_and_survival_pr``, ...)
    accept either type.
    """

    birth: RateFunction
    death: RateFunction
    n_nodes: int
    edges: jax.Array  # (S + 1,) segment boundaries 0 = e_0 <= ... <= e_S = T
    gamma_total: jax.Array
    log_i_total: jax.Array
    log_l_total: jax.Array
    lam_total: jax.Array
    log_i_before: jax.Array  # (S,) log of the mu-integral over earlier segments
    log_i_after: jax.Array  # (S,) log of the mu-integral over later segments
    log_l_before: jax.Array  # (S,) log of the lambda-integral over earlier segments


_LOG_TWO = float(np.log(2.0))
_LOG_EIGHT = float(np.log(8.0))
_DECIDE_NODES = 4
"""Gauss-Legendre nodes of the estimate that picks the integral to evaluate."""

AgeTerms = NestedTerms | GeneralTerms
"""Either kind of precomputed terms; the functions below dispatch on the type."""


# ---------------------------------------------------------------------------
# Quadrature primitives
# ---------------------------------------------------------------------------


@functools.cache
def _unit_rule(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on ``[-1, 1]``, computed once per size.

    Abramowitz and Stegun (1964), section 25.4 (Gauss quadrature, Legendre case).
    """
    return np.polynomial.legendre.leggauss(n_nodes)


def gauss_legendre(
    lo: jax.Array, hi: jax.Array, n_nodes: int
) -> tuple[jax.Array, jax.Array]:
    """Gauss-Legendre nodes and weights on each interval ``[lo, hi]``.

    ``lo`` and ``hi`` may have any (equal) shape ``S``;
    both results have shape ``S + (n_nodes,)``, and empty intervals get zero weight.
    The unit rule is cached per ``n_nodes``, so this is safe under ``jit``.
    """
    xi, wi = _unit_rule(n_nodes)
    half = 0.5 * (hi - lo)
    return (0.5 * (lo + hi))[..., None] + half[..., None] * xi, half[..., None] * wi


def _log_gamma_neg(birth: RateFunction, death: RateFunction, x: jax.Array) -> jax.Array:
    r"""$-\Gamma(0, x]$ for each ``x``."""
    zero = jnp.zeros_like(x)
    return death.integral(zero, x) - birth.integral(zero, x)


def _log_integral(
    weight: RateFunction,
    birth: RateFunction,
    death: RateFunction,
    lo: jax.Array,
    hi: jax.Array,
    *,
    n_nodes: int,
) -> jax.Array:
    r"""$\ln\int_{lo}^{hi} w(t)\,e^{-\Gamma(0,t]}\,dt$ by Gauss-Legendre.

    Formula and symbols: see the module docstring.

    ``lo`` and ``hi`` may have any (equal) shape; the result has that shape.
    ``LOG_ZERO`` is returned for an empty interval or an identically zero weight.
    """
    x, w = gauss_legendre(lo, hi, n_nodes)
    log_f = log_or_floor(weight(x)) + _log_gamma_neg(birth, death, x)
    peak = jax.lax.stop_gradient(jnp.max(log_f, axis=-1, keepdims=True))
    total = jnp.sum(w * jnp.exp(log_f - peak), axis=-1)
    positive = total > 0
    return jnp.where(
        positive,
        jnp.log(jnp.where(positive, total, 1.0)) + peak[..., 0],
        LOG_ZERO,
    )


def _segment_edges(birth: RateFunction, death: RateFunction) -> jax.Array:
    inner = jnp.sort(jnp.concatenate([birth.breakpoints, death.breakpoints]))
    end = birth.end_time
    return jnp.concatenate([jnp.zeros(1, dtype=jnp.float64), inner, end[None]])


def _segment_edges_with_atoms(
    birth: RateFunction, death: DeathWithDisasters
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Segment edges with one zero-length segment after each disaster.

    Returns the edges, the mask of the atom segments (shape ``(S,)``) and the
    log survival of each segment's atom (zero elsewhere).
    ``death.breakpoints`` already holds each disaster time once; a second copy,
    sorted after it, closes the zero-length segment.
    """
    d_times, d_log_theta = disaster_arrays(death.disasters)
    inner = jnp.concatenate([birth.breakpoints, death.breakpoints, d_times])
    n, m = inner.shape[0] - d_times.shape[0], d_times.shape[0]
    flag = jnp.concatenate([jnp.zeros(n), jnp.ones(m)])
    log_theta = jnp.concatenate([jnp.zeros(n), d_log_theta])
    order = jnp.lexsort((flag, inner))
    end = birth.end_time
    edges = jnp.concatenate([jnp.zeros(1, dtype=jnp.float64), inner[order], end[None]])
    # The segment ending at an atom edge is the zero-length atom segment.
    is_atom = jnp.concatenate([flag[order], jnp.zeros(1)]) > 0
    return edges, is_atom, jnp.concatenate([log_theta[order], jnp.zeros(1)])


# ---------------------------------------------------------------------------
# Precomputation
# ---------------------------------------------------------------------------


def general_terms(
    birth: RateFunction,
    death: RateFunction,
    *,
    n_nodes: int = DEFAULT_NODES,
    disasters: Disasters | None = None,
) -> GeneralTerms:
    r"""Precompute the segment integrals behind $\mathcal W$.

    Formula and symbols: see the module docstring.

    Parameters
    ----------
    birth, death : RateFunction
        Birth and death rates on the same observation window.
    n_nodes : int
        Gauss-Legendre nodes per segment.
    disasters : Disasters | None
        Disasters before the end time, or ``None``.
        The returned ``death`` is then the wrapped
        :class:`~bdpinf.models.disasters.DeathWithDisasters`.

    """
    disasters = active_disasters(disasters, birth.end_time)
    if disasters is not None and not isinstance(death, DeathWithDisasters):
        death = DeathWithDisasters(death, disasters)
    if isinstance(death, DeathWithDisasters):
        edges, is_atom, log_theta = _segment_edges_with_atoms(birth, death)
    else:
        edges, is_atom, log_theta = _segment_edges(birth, death), None, None
    lo, hi = edges[:-1], edges[1:]
    log_i_seg = _log_integral(death, birth, death, lo, hi, n_nodes=n_nodes)
    log_l_seg = _log_integral(birth, birth, death, lo, hi, n_nodes=n_nodes)
    if is_atom is not None and log_theta is not None:
        # The atom of mu at t_d: (p/theta) e^{-Gamma(0, t_d^-]}, with
        # -Gamma(0, t_d^-] = -Gamma(0, t_d] + ln(theta) (the wrapped integral
        # includes the atom at t_d), i.e. p e^{-Gamma(0, t_d]}.
        log_p = log_or_floor(-jnp.expm1(log_theta))
        atom = log_p + _log_gamma_neg(birth, death, hi)
        log_i_seg = jnp.where(is_atom, atom, log_i_seg)
    if log_i_seg.shape[0] == 1:  # static: nothing to accumulate
        log_i_total = log_i_seg[0]
        log_l_total = log_l_seg[0]
        log_i_before = jnp.full_like(log_i_seg, LOG_ZERO)
        log_i_after = jnp.full_like(log_i_seg, LOG_ZERO)
        log_l_before = jnp.full_like(log_l_seg, LOG_ZERO)
    else:
        cum_i = jax.lax.cumlogsumexp(log_i_seg)
        log_i_total = cum_i[-1]
        log_l_total = jax.lax.cumlogsumexp(log_l_seg)[-1]
        log_i_before = jnp.concatenate([jnp.full((1,), LOG_ZERO), cum_i[:-1]])
        log_i_after = jnp.concatenate(
            [
                jax.lax.cumlogsumexp(log_i_seg, reverse=True)[1:],
                jnp.full((1,), LOG_ZERO),
            ]
        )
        cum_l = jax.lax.cumlogsumexp(log_l_seg)
        log_l_before = jnp.concatenate([jnp.full((1,), LOG_ZERO), cum_l[:-1]])
    zero, end = jnp.zeros_like(edges[-1]), edges[-1]
    return GeneralTerms(
        birth=birth,
        death=death,
        n_nodes=n_nodes,
        edges=edges,
        gamma_total=birth.integral(zero, end) - death.integral(zero, end),
        log_i_total=log_i_total,
        log_l_total=log_l_total,
        lam_total=birth.integral(zero, end),
        log_i_before=log_i_before,
        log_i_after=log_i_after,
        log_l_before=log_l_before,
    )


def _same_epochs(birth: PiecewiseConstantRate, death: PiecewiseConstantRate) -> bool:
    """Whether two piecewise-constant rates share epochs (assumed if traced)."""
    a, b = birth.epoch_end_times, death.epoch_end_times
    if a.shape != b.shape:
        return False
    if isinstance(a, jax.core.Tracer) or isinstance(b, jax.core.Tracer):
        return True
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def terms_for(
    birth: RateFunction,
    death: RateFunction,
    *,
    n_nodes: int = DEFAULT_NODES,
    method: str = "auto",
    disasters: Disasters | None = None,
) -> AgeTerms:
    """Choose the backend for a pair of rates.

    ``method="auto"`` uses the exact epoch-wise terms of
    :mod:`bdpinf.models.math_nested` when both rates are piecewise constant
    on the same epochs and quadrature otherwise;
    ``method="quadrature"`` forces quadrature (an independent oracle).
    ``disasters`` (:mod:`bdpinf.models.disasters`) are passed to either backend;
    a :class:`~bdpinf.models.disasters.DeathWithDisasters` death rate is
    unwrapped into its base rate and disasters.
    """
    if isinstance(death, DeathWithDisasters):
        if disasters is not None and disasters != death.disasters:
            msg = "disasters given twice, as an argument and in the death rate"
            raise ValueError(msg)
        death, disasters = death.base, death.disasters
    if (
        method == "auto"
        and isinstance(birth, PiecewiseConstantRate)
        and isinstance(death, PiecewiseConstantRate)
        and _same_epochs(birth, death)
    ):
        return math_nested.nested_terms(
            birth.values, death.values, birth.epoch_end_times, disasters
        )
    return general_terms(birth, death, n_nodes=n_nodes, disasters=disasters)


# ---------------------------------------------------------------------------
# Age densities
# ---------------------------------------------------------------------------


def spine_log_atom(terms: AgeTerms) -> jax.Array:
    r"""Log of $\Pr(A^* = T) = \mathcal W(T)\,e^{-\Lambda(0,T]}$.

    Formula and symbols: see the module docstring.

    """
    return math_nested.spine_log_atom(terms)


def _segment_of(terms: GeneralTerms, s: jax.Array) -> jax.Array:
    r"""Index of the segment ``(e_k, e_{k+1}]`` containing each ``s``.

    A disaster time $t_d$ ends the segment before the zero-length atom
    segment, so the sums before and after ``k`` give the left limit at
    $s = t_d$; :func:`_log_theta_at` puts $\Gamma$ and $M$ on the same side.
    """
    return jnp.clip(
        jnp.searchsorted(terms.edges[1:], s, side="left"), 0, terms.edges.shape[0] - 2
    )


def _log_theta_at(death: RateFunction, s: jax.Array) -> jax.Array:
    r"""Return $\sum \ln\theta_d$ over the disasters at exactly ``s`` (else 0).

    ``death.integral(0, s)`` includes the atom $m_d = -\ln\theta_d$ at
    $s = t_d$ and ``death.integral(s, T)`` excludes it (the right limit);
    adding ``_log_theta_at`` to the first and subtracting it from the second
    gives the left limit, consistent with :func:`_segment_of` (issue #14).
    """
    if not isinstance(death, DeathWithDisasters):
        return jnp.zeros_like(s)
    times, log_theta = disaster_arrays(death.disasters)
    at = times == s[..., None]
    return jnp.sum(jnp.where(at, log_theta, 0.0), axis=-1)


def _gamma_before(terms: GeneralTerms, s: jax.Array) -> jax.Array:
    r"""Return $\Gamma(0, s^-)$: a disaster at exactly ``s`` is not yet included."""
    zero = jnp.zeros_like(s)
    birth, death = terms.birth, terms.death
    return birth.integral(zero, s) - death.integral(zero, s) - _log_theta_at(death, s)


def _death_after(terms: GeneralTerms, s: jax.Array) -> jax.Array:
    r"""Return $M(s^-, T]$: a disaster at exactly ``s`` is included."""
    return terms.death.integral(s, terms.edges[-1]) - _log_theta_at(terms.death, s)


def _log_i_at(terms: GeneralTerms, s: jax.Array, k: jax.Array) -> jax.Array:
    r"""$\ln I(s)$ for ``s`` inside segment ``k``."""
    birth, death = terms.birth, terms.death
    part = _log_integral(death, birth, death, terms.edges[k], s, n_nodes=terms.n_nodes)
    return jnp.logaddexp(terms.log_i_before[k], part)


def _log_w_at(terms: GeneralTerms, s: jax.Array, k: jax.Array) -> jax.Array:
    r"""$\ln\mathcal W(s)$ for ``s`` inside segment ``k``.

    $\mathcal W = e^{\Gamma}(1 + I)$ is the paper's own notation; the odds
    $I$ of extinction is Kendall's (1948) $\rho$ up to the notation (REF?:
    Kendall (1948) equation number not verified).

    Formula and symbols: see the module docstring.

    """
    return _gamma_before(terms, s) + jnp.logaddexp(0.0, _log_i_at(terms, s, k))


def log_non_spine_cdf_kernel(terms: GeneralTerms, s: jax.Array) -> jax.Array:
    r"""$\ln G(s)$ with $G = (\mathcal W(s) - 1)\,e^{-M(s,T]}$, one partial integral.

    Formula and symbols: see the docstring of :mod:`bdpinf.models.math_age_masses`.

    $G' = \lambda\mathcal W e^{-M}$ and $G(0) = 0$, so the non-spine mass of the
    ages $[a_1, a_2]$ is $[G(T-a_1) - G(T-a_2)] / (\mathcal W(T) - 1)$.
    Uses $\mathcal W(s) - 1 = e^{\Gamma(0,s]} L(s)$ with $L$ the
    $\lambda$-integral, which is subtraction-free in log space.
    """
    birth, death = terms.birth, terms.death
    k = _segment_of(terms, s)
    part = _log_integral(birth, birth, death, terms.edges[k], s, n_nodes=terms.n_nodes)
    log_l_s = jnp.logaddexp(terms.log_l_before[k], part)
    return _gamma_before(terms, s) + log_l_s - _death_after(terms, s)


def log_spine_cdf_kernel(terms: GeneralTerms, s: jax.Array) -> jax.Array:
    r"""$\ln H(s)$, the CDF of the spine's birth time $s$ (atom at $s = 0$).

    Formula and symbols: see the docstring of :mod:`bdpinf.models.math_age_masses`.

    $H(s) = e^{-\Lambda(s,T]}(L_\mu(s,T) + e^{\Gamma(s,T]})$ with
    $H(T) = 1$, so the spine mass of the ages $[a_1, a_2]$ is
    $H(T-a_1) - H(T-a_2)$, and the range that contains $T$ takes the atom.
    """
    birth, death = terms.birth, terms.death
    end = terms.edges[-1]
    k = _segment_of(terms, s)
    part = _log_integral(
        death, birth, death, s, terms.edges[k + 1], n_nodes=terms.n_nodes
    )
    log_l_mu = restore_neg_inf(
        terms.gamma_total + jnp.logaddexp(part, terms.log_i_after[k])
    )
    # Gamma(s, T] at the left limit, like L_mu from the segment lookup: at
    # s = t_d both include the disaster (issue #14).
    return -birth.integral(s, end) + jnp.logaddexp(
        log_l_mu, terms.gamma_total - _gamma_before(terms, s)
    )


def _log_minus(big: jax.Array, small: jax.Array) -> jax.Array:
    """``ln(e^big - e^small)``, ``-inf`` where ``small >= big`` (safe gradient)."""
    delta = small - big
    below = delta < 0.0
    safe = jnp.where(below, delta, -1.0)
    return jnp.where(below, big + jnp.log(-jnp.expm1(safe)), -jnp.inf)


def log_cdf_kernels(terms: GeneralTerms, s: jax.Array) -> tuple[jax.Array, jax.Array]:
    r"""$(\ln G(s), \ln H(s))$ from one partial integral per point.

    Formula and symbols: see the docstring of :mod:`bdpinf.models.math_age_masses`.

    The same values as :func:`log_non_spine_cdf_kernel` and
    :func:`log_spine_cdf_kernel`, which need a $\lambda$-integral and a
    $\mu$-integral each.
    With $E = e^{-\Lambda(s,T] + \Gamma(0,T]}$ and $u = e^{-\Gamma(0,s]}$,
    $G(s) = E\,L(s)$ and $H(s) = E\,(I(T) - I(s) + u)$, and
    $L(s) = I(s) + 1 - u$ (because
    $\int_0^s (\lambda - \mu) e^{-\Gamma(0,t]} dt = 1 - u$, disaster atoms
    included), so
    $G(s)/E + H(s)/E = S = 1 + I(T)$ for every $s$.
    The smaller of the two is integrated (the $\lambda$-integral $L(s)$, or the
    $\mu$-tail $I(T) - I(s)$ plus $u$) and the other is $S$ minus it, at least
    $S/2$, so the subtraction loses at most a factor 2 in relative accuracy.
    The choice uses exact lower bounds on the derived quantity,
    $H/E \ge \max(u, S - L(e_{k+1}))$ and $L \ge \max(1 - u, L(e_k))$ for $s$ in
    segment $[e_k, e_{k+1}]$, and takes the larger; only if both are below $S/8$
    (possible only when $I(T) > 1$) does a 4-node estimate of $L(s)$ decide.
    """
    birth, death = terms.birth, terms.death
    end = terms.edges[-1]
    k = _segment_of(terms, s)
    gam = _gamma_before(terms, s)
    log_s_total = jnp.logaddexp(0.0, terms.log_i_total)
    log_half = log_s_total - _LOG_TWO
    log_l_edges = jnp.concatenate([terms.log_l_before, terms.log_l_total[None]])
    head_lo, head_hi = terms.edges[k], terms.edges[k + 1]
    # Exact lower bounds on the quantity each choice derives by subtraction:
    # head derives H/E >= max(u, S - L(edge after s)),
    # tail derives L >= max(1 - u, L(edge before s)).
    log_one_minus_u = _log_minus(jnp.zeros_like(gam), -gam)
    bound_head = jnp.maximum(-gam, _log_minus(log_s_total, log_l_edges[k + 1]))
    bound_tail = jnp.maximum(log_one_minus_u, terms.log_l_before[k])
    clear = jnp.maximum(bound_head, bound_tail) >= log_s_total - _LOG_EIGHT
    estimate = jnp.logaddexp(
        terms.log_l_before[k],
        _log_integral(birth, birth, death, head_lo, s, n_nodes=_DECIDE_NODES),
    )
    use_head = jax.lax.stop_gradient(
        jnp.where(clear, bound_head >= bound_tail, estimate <= log_half)
    )

    def weight(x: jax.Array) -> jax.Array:
        return jnp.where(use_head[..., None], birth(x), death(x))

    lo = jnp.where(use_head, head_lo, s)
    hi = jnp.where(use_head, s, head_hi)
    part = _log_integral(weight, birth, death, lo, hi, n_nodes=terms.n_nodes)  # pyright: ignore[reportArgumentType]
    rest = jnp.where(use_head, terms.log_l_before[k], terms.log_i_after[k])
    log_found = jnp.logaddexp(rest, part)
    # Head: L(s) found, H/E = S - L.  Tail: I(T) - I(s) found, H/E = tail + u.
    log_h_over_e_tail = jnp.logaddexp(log_found, -gam)
    log_l = jnp.where(use_head, log_found, _log_minus(log_s_total, log_h_over_e_tail))
    log_h_over_e = jnp.where(
        use_head, _log_minus(log_s_total, log_found), log_h_over_e_tail
    )
    log_g = gam + log_l - _death_after(terms, s)
    log_h = -birth.integral(s, end) + terms.gamma_total + log_h_over_e
    return log_g, log_h


def log_nested_w(terms: AgeTerms, b: jax.Array) -> jax.Array:
    r"""Return $\ln\mathcal W(b)$ at times ``b`` (clipped to ``[0, T]``).

    Formula and symbols: see the module docstring.

    """
    if isinstance(terms, NestedTerms):
        return math_nested.log_nested_w(terms, b)
    b = jnp.clip(jnp.asarray(b, dtype=jnp.float64), 0.0, terms.edges[-1])
    return _log_w_at(terms, b, _segment_of(terms, b))


class _Pass(NamedTuple):
    """Per-age quantities shared by the non-spine and spine densities."""

    ages: jax.Array
    s: jax.Array  # birth time ``T - age`` of each individual
    k: jax.Array  # segment containing ``s``
    log_birth: jax.Array  # -inf where the rate is zero


def _prepare(terms: GeneralTerms, ages: jax.Array) -> _Pass:
    ages = jnp.asarray(ages, dtype=jnp.float64)
    end = terms.edges[-1]
    s = jnp.clip(end - ages, 0.0, end)
    birth_s = terms.birth(s)
    log_birth = jnp.where(birth_s > 0, log_or_floor(birth_s), -jnp.inf)
    return _Pass(ages, s, _segment_of(terms, s), log_birth)


# Formula and symbols: see the module docstring.
def _non_spine(terms: GeneralTerms, p: _Pass) -> jax.Array:
    log_norm = math_nested.log_nested_w_minus_one(terms)
    value = (
        p.log_birth + _log_w_at(terms, p.s, p.k) - _death_after(terms, p.s) - log_norm
    )
    return jnp.where(log_norm < 0.5 * LOG_ZERO, -jnp.inf, value)


# Formula and symbols: see the module docstring.
def _log_tail_i(terms: GeneralTerms, p: _Pass) -> jax.Array:
    r"""$\ln(I(T) - I(s)) = \ln L_\mu(s, T) - \Gamma(0, T]$, subtraction-free."""
    birth, death = terms.birth, terms.death
    part = _log_integral(
        death, birth, death, p.s, terms.edges[p.k + 1], n_nodes=terms.n_nodes
    )
    return jnp.logaddexp(part, terms.log_i_after[p.k])


# Formula and symbols: see the module docstring.
def _spine(terms: GeneralTerms, p: _Pass, *, atom_at_boundary: bool) -> jax.Array:
    birth, end = terms.birth, terms.edges[-1]
    log_l_mu = restore_neg_inf(terms.gamma_total + _log_tail_i(terms, p))
    continuous = p.log_birth - birth.integral(p.s, end) + log_l_mu
    if atom_at_boundary:
        return jnp.where(p.ages >= end, spine_log_atom(terms), continuous)
    return continuous


def non_spine_log_density(terms: AgeTerms, ages: jax.Array) -> jax.Array:
    r"""Log density of the non-spine age $A$ at ``ages`` (no atom).

    Formula and symbols: see the module docstring.

    """
    if isinstance(terms, NestedTerms):
        return math_nested.non_spine_log_density(terms, ages)
    return _non_spine(terms, _prepare(terms, ages))


def spine_log_density(
    terms: AgeTerms, ages: jax.Array, *, atom_at_boundary: bool = True
) -> jax.Array:
    r"""Log density of $A^*$; ages ``>= T`` score the atom if ``atom_at_boundary``.

    Formula and symbols: see the module docstring.

    """
    if isinstance(terms, NestedTerms):
        return math_nested.spine_log_density(
            terms, ages, atom_at_boundary=atom_at_boundary
        )
    return _spine(terms, _prepare(terms, ages), atom_at_boundary=atom_at_boundary)


def age_log_densities(
    terms: AgeTerms, ages: jax.Array, *, atom_at_boundary: bool = True
) -> tuple[jax.Array, jax.Array]:
    """Return ``(non_spine, spine)`` log densities sharing one pass.

    Formula and symbols: see the module docstring.

    """
    if isinstance(terms, NestedTerms):
        return math_nested.age_log_densities(
            terms, ages, atom_at_boundary=atom_at_boundary
        )
    p = _prepare(terms, ages)
    return _non_spine(terms, p), _spine(terms, p, atom_at_boundary=atom_at_boundary)


def non_spine_log_density_and_spine_ratio(
    terms: AgeTerms, ages: jax.Array
) -> tuple[jax.Array, jax.Array]:
    r"""Return $\ln f(a)$ and $\ln(f^*(a)/f(a))$ sharing one pass.

    With $s = T - a$ the birth rate and the exponentials cancel in the ratio:
    $f^*(a)/f(a) = (\mathcal W(T) - 1)\,(I(T) - I(s)) / (1 + I(s))$,
    the spine weight of ``bdsurv`` times the age-independent $\mathcal W(T) - 1$
    (section "Unknown Spine (Default Inference Path)" of ``docs/likelihoods.qmd``).
    The atom $\Pr(A^*=T)$ is not used: one age at ``T`` makes the spine
    known (:func:`bdpinf.inference.likelihood.resolve_spine_ages`), so ages at
    ``T`` get the continuous limit $(\mathcal W(T) - 1)\,I(T)$.
    """
    if isinstance(terms, NestedTerms):
        return math_nested.non_spine_log_density_and_spine_ratio(terms, ages)
    p = _prepare(terms, ages)
    log_norm = math_nested.log_nested_w_minus_one(terms)
    softplus_i_s = jnp.logaddexp(0.0, _log_i_at(terms, p.s, p.k))
    log_f = p.log_birth + _gamma_before(terms, p.s) + softplus_i_s
    log_f = log_f - _death_after(terms, p.s) - log_norm
    log_f = jnp.where(log_norm < 0.5 * LOG_ZERO, -jnp.inf, log_f)
    log_ratio = log_norm + restore_neg_inf(_log_tail_i(terms, p)) - softplus_i_s
    return log_f, log_ratio
