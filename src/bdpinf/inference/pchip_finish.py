r"""Finish a stalled pchip fit in natural rates, holding the kinks and bounds.

With fixed knot times, the likelihood of a ``pchip`` rate is a smooth function of
the knot values except on a few hyperplanes, the *kinks*
(:func:`~bdpinf.models.rate_functions.pchip_kink_rows`):
two neighbouring values equal, or the end slope at zero or at three times the
end secant.
Each is one linear equation in the values.
A rate may also run to a bound (zero, or the cap of an ``interval`` parameter),
which the log and logit transforms put at infinity.
Newton's method on the transformed scale cannot stop at either: the likelihood
is not differentiable on a kink, and a bound is never reached, so the fit crawls
(hundreds of iterations, several optimiser restarts, no convergence).

:func:`make_finisher` returns the finish that :func:`~bdpinf.inference.fitting.fit`
runs when a fit of such a model has not met the gradient test.
It works in the natural rates, scaled by their current size, where kinks and
bounds are linear:

1. every kink and bound the iterate has reached is held, as an equation of an
   active set (the caller's fixed values and equality groups already hold,
   because the unknowns are the free rates);
2. a trust-region Newton method runs on the free directions of the held set;
3. each held row is tested: if the log-likelihood rises on moving off it
   (both sides of a kink, the inside of a bound), the row is released and the
   iterate steps off it;
4. the finish has converged when the Newton decrement on the free directions is
   below ``DECREMENT_TOL``, the reduced Hessian is positive semi-definite to rounding
   and no held row is released.

A rate held at a bound sits ``BOUND_FLOOR`` of the typical rate above it,
so every value stays finite on the transformed scale
(the log-likelihood does not depend on the floor to within a few units in the
sixth decimal, see ``docs/spline_rates.qmd``).
The finish never returns a point worse than the one it started from.
"""

import dataclasses
import logging
import re
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
import scipy.linalg
import scipy.optimize
from numpy.typing import NDArray

from bdpinf.inference.constraints import (
    IDENTITY_CODE,
    INTERVAL_CODE,
    LOG_CODE,
    LOGIT_CODE,
    CompiledConstraints,
)
from bdpinf.inference.rate_models import BirthDeathModel
from bdpinf.models.rate_functions import KINK_RTOL, pchip_kink_rows

__all__ = ["FinishOutcome", "make_finisher"]

logger = logging.getLogger(__name__)

DECREMENT_TOL = 1e-3
"""Largest predicted remaining gain in log-likelihood of a converged finish."""

EIG_TOL = 1e-6
"""Relative tolerance on the smallest eigenvalue of the reduced Hessian."""

BOUND_FLOOR = 1e-9
"""Distance of a held bound from the bound, as a fraction of the median rate."""

RISE_TOL = 1e-7
"""A held row is released if the log-likelihood rises by more than this off it."""

NO_LOSS = 1e-8
"""Largest increase in the negative log-likelihood that the finish may cause."""

_STEP = 1e-3  # relative size of the step off a held row
_EDGE = (
    0.1  # a crawling coordinate within this fraction of its range of a bound is held
)
_NEAR = 1e-3  # a coordinate this close (relative) to a bound, pushing out, is held
_MAX_ROUNDS = 30
_STALE_ROUNDS = 2  # rounds with no progress that end the finish
_INNER_ITER = 40
_WALL = 1e12
_FLAT = 1e-10
_KNOT_PARAM = re.compile(r"^(?P<prefix>birth|death)\.knot(?P<index>\d+)$")
_KNOT_TIME = re.compile(r"^tau\d+$")
_MIN_KNOTS = 3  # fewer knots have no kinks

FINISH_TEST = (
    f"finish: Newton decrement below {DECREMENT_TOL:g} on the free directions "
    "of the held set, "
    "reduced Hessian positive semi-definite, no held kink or bound released"
)
"""Statement of the convergence test the finish met (``FitResult.convergence_test``)."""


@dataclasses.dataclass(frozen=True)
class FinishOutcome:
    """Result of one finish."""

    x: NDArray[np.float64]
    nll: float
    grad_norm: float
    n_iter: int
    n_evals: int
    converged: bool
    kinks: tuple[str, ...]
    bounds: tuple[str, ...]
    message: str


@dataclasses.dataclass(frozen=True)
class _Row:
    """A held linear equation ``a . z = b`` in the free natural rates."""

    key: str
    a: NDArray[np.float64]
    b: float
    kind: str  # "kink", "lower" or "upper"
    index: int = -1  # the coordinate of a bound


@dataclasses.dataclass(frozen=True)
class _Pchip:
    """Where the knot values of one pchip rate sit in the parameter vector."""

    prefix: str
    positions: tuple[int, ...]


def _pchip_rates(
    model: BirthDeathModel, compiled: CompiledConstraints
) -> tuple[_Pchip, ...]:
    """Find the pchip rates with at least three knots and fixed knot times."""
    names = [p.name for p in compiled.params]
    for k, name in enumerate(names):
        if _KNOT_TIME.match(name) and not compiled.is_fixed[k]:
            return ()
    found = []
    for prefix, family in (("birth", model.birth), ("death", model.death)):
        if getattr(family, "kind", None) != "pchip":
            continue
        knots = sorted(
            (int(m["index"]), k)
            for k, name in enumerate(names)
            if (m := _KNOT_PARAM.match(name)) and m["prefix"] == prefix
        )
        if len(knots) >= _MIN_KNOTS:
            found.append(_Pchip(prefix, tuple(k for _, k in knots)))
    return tuple(found)


def _null(rows: NDArray[np.float64], n: int) -> NDArray[np.float64]:
    """Orthonormal basis of the null space of ``rows`` (all of ``R^n`` if empty)."""
    if rows.shape[0] == 0:
        return np.eye(n)
    return scipy.linalg.null_space(rows)


class _Eval:
    """Value, gradient and (lazily) Hessian of the objective at one point."""

    def __init__(
        self, nll: float, gz: NDArray[np.float64], gx: NDArray[np.float64]
    ) -> None:
        self.nll = nll
        self.gz = gz
        self.gx = gx
        self.hz: NDArray[np.float64] | None = None


@dataclasses.dataclass
class _Run:
    """The state of one finish."""

    z: NDArray[np.float64]
    nll: dataclasses.InitVar[float]
    held: dict[str, _Row] = dataclasses.field(default_factory=dict)
    blocked: set[str] = dataclasses.field(default_factory=set)
    pending: list[_Row] = dataclasses.field(default_factory=list)
    best_z: NDArray[np.float64] = dataclasses.field(init=False)
    best_nll: float = dataclasses.field(init=False)
    last: float = dataclasses.field(init=False)
    progress: float = dataclasses.field(init=False)
    n_iter: int = 0
    stale: int = 0
    converged: bool = False

    def __post_init__(self, nll: float) -> None:
        self.best_z = self.z.copy()
        self.best_nll = self.last = self.progress = nll


class _Finisher:
    """The finish for one prepared problem (see :func:`make_finisher`)."""

    def __init__(
        self,
        problem: Any,
        model: BirthDeathModel,
        penalty: float,
        pchips: tuple[_Pchip, ...],
    ) -> None:
        compiled: CompiledConstraints = problem.compiled
        self.problem = problem
        self.model = model
        self.compiled = compiled
        self.penalty = penalty
        self.pchips = pchips
        n, nf = len(compiled.params), compiled.n_free
        self.n_free = nf
        self.proj = np.zeros((n, nf))
        for i in range(n):
            if not compiled.is_fixed[i]:
                self.proj[i, compiled.source[i]] = 1.0
        self.const = np.where(compiled.is_fixed, compiled.fixed_natural, 0.0)
        slots = compiled.free_indices
        self.codes = compiled.codes[slots]
        lo = np.where(self.codes == LOGIT_CODE, 0.0, compiled.lower[slots])
        hi = np.where(self.codes == LOGIT_CODE, 1.0, compiled.upper[slots])
        self.lo = np.where(self.codes == IDENTITY_CODE, -np.inf, lo)
        self.hi = np.where(
            (self.codes == IDENTITY_CODE) | (self.codes == LOG_CODE), np.inf, hi
        )
        self.names = compiled.free_names
        self.n_evals = 0
        self._cache: tuple[bytes, _Eval] | None = None

    # -- transform between natural rates and the optimiser's coordinates -------

    def _to_x(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        with np.errstate(all="ignore"):
            bounded = (self.codes == INTERVAL_CODE) | (self.codes == LOGIT_CODE)
            x = np.where(self.codes == LOG_CODE, np.log(z - self.lo), z)
            return np.where(bounded, np.log((z - self.lo) / (self.hi - z)), x)

    def _derivatives(
        self, z: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """First and second derivative of the coordinate with respect to ``z``."""
        with np.errstate(all="ignore"):
            below = 1.0 / (z - self.lo)
            above = np.where(np.isfinite(self.hi), 1.0 / (self.hi - z), 0.0)
            d1 = np.where(self.codes == IDENTITY_CODE, 1.0, below + above)
            d2 = np.where(self.codes == IDENTITY_CODE, 0.0, -(below**2) + above**2)
        return d1, d2

    def _natural(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        full = np.asarray(self.compiled.expand(jnp.asarray(x)), dtype=np.float64)
        return full[self.compiled.free_indices]

    # -- evaluation ------------------------------------------------------------

    def _inside(self, z: NDArray[np.float64]) -> bool:
        slack = 1e-10 * self.scale
        return bool(
            np.all(z >= self.floor_lo - slack) and np.all(z <= self.floor_hi + slack)
        )

    def _eval(self, z: NDArray[np.float64]) -> _Eval | None:
        """Evaluate the objective; ``None`` outside the box or not finite."""
        z = np.clip(z, self.floor_lo, self.floor_hi)
        key = z.tobytes()
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        x = self._to_x(z)
        if not np.all(np.isfinite(x)):
            return None
        self.n_evals += 1
        value, gx = self.problem.value_and_grad(jnp.asarray(x))
        value, gx = float(value), np.asarray(gx, dtype=np.float64)
        if value >= self.penalty or not np.all(np.isfinite(gx)):
            return None
        d1, _ = self._derivatives(z)
        out = _Eval(value, d1 * gx, gx)
        self._cache = (key, out)
        return out

    def _hessian(self, z: NDArray[np.float64], ev: _Eval) -> NDArray[np.float64]:
        if ev.hz is None:
            z = np.clip(z, self.floor_lo, self.floor_hi)
            hx = np.asarray(
                self.problem.hessian(jnp.asarray(self._to_x(z))), dtype=np.float64
            )
            d1, d2 = self._derivatives(z)
            ev.hz = hx * np.outer(d1, d1) + np.diag(ev.gx * d2)
        return ev.hz

    def _nll(self, z: NDArray[np.float64]) -> float:
        """Negative log-likelihood at ``z`` (``inf`` outside the box)."""
        if not self._inside(z):
            return float("inf")
        x = self._to_x(np.clip(z, self.floor_lo, self.floor_hi))
        value = float(self.problem.nll(jnp.asarray(x)))
        return value if value < self.penalty and np.isfinite(value) else float("inf")

    # -- kinks and bounds ------------------------------------------------------

    def _snapped_full(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        """Full natural vector with rates at a floor snapped to their bound."""
        snap = np.where(z <= self.floor_lo + 3 * self.delta, self.lo, z)
        snap = np.where(snap >= self.floor_hi - 3 * self.delta, self.hi, snap)
        return self.proj @ snap + self.const

    def _kink_rows(self, z: NDArray[np.float64]) -> list[_Row]:
        full = self._snapped_full(z)
        rates = self.model.rates(jnp.asarray(full))
        out = []
        for pchip in self.pchips:
            rate = rates[0 if pchip.prefix == "birth" else 1]
            times = np.asarray(rate.epoch_end_times, dtype=np.float64)
            m = len(pchip.positions)
            grid = np.concatenate([[0.0], times])[:m]
            values = full[list(pchip.positions)]
            for label, row in pchip_kink_rows(values, grid, rtol=KINK_RTOL):
                full_row = np.zeros(len(full))
                full_row[list(pchip.positions)] = row
                a = full_row @ self.proj
                if np.linalg.norm(a) <= 1e-12 * np.linalg.norm(full_row):
                    continue  # a tie of values that an equality group makes equal
                out.append(
                    _Row(
                        f"{pchip.prefix} {self._describe(label)}",
                        a,
                        -float(full_row @ self.const),
                        "kink",
                    )
                )
        return out

    @staticmethod
    def _describe(label: str) -> str:
        if label.startswith("tie "):
            j = int(label.split()[1])
            return f"knot{j} = knot{j + 1}"
        return label

    def _bound_rows(
        self, z: NDArray[np.float64], ev: _Eval, *, crawling: bool
    ) -> list[_Row]:
        """Bounds that the iterate is at, or that a Newton step along it would cross.

        A coordinate is held when the likelihood still rises towards the bound and
        it is within ``_NEAR`` of the bound or, if the Newton method is crawling
        (see :meth:`_advance`), its own Newton step (gradient over curvature)
        reaches it.
        A coordinate with no bound on a side is never held there.
        """
        reach = np.zeros(self.n_free)
        if crawling:
            diag = np.diag(self._hessian(z, ev))
            with np.errstate(all="ignore"):
                reach = np.where(
                    diag > 0, np.abs(ev.gz) / np.where(diag > 0, diag, 1.0), np.inf
                )
        width = self.hi - self.lo
        out = []
        for k in range(self.n_free):
            unit = np.zeros(self.n_free)
            unit[k] = 1.0
            near = _NEAR * self.scale[k]
            to_lo = z[k] - self.floor_lo[k]
            to_hi = self.floor_hi[k] - z[k]
            if (
                ev.gz[k] > 0
                and np.isfinite(to_lo)
                and (to_lo <= near or (reach[k] >= to_lo and to_lo <= _EDGE * width[k]))
            ):
                out.append(
                    _Row(f"{self.names[k]} lower", unit, self.floor_lo[k], "lower", k)
                )
            elif (
                ev.gz[k] < 0
                and np.isfinite(to_hi)
                and (to_hi <= near or (reach[k] >= to_hi and to_hi <= _EDGE * width[k]))
            ):
                out.append(
                    _Row(f"{self.names[k]} upper", unit, self.floor_hi[k], "upper", k)
                )
        return out

    # -- linear algebra on the held set ----------------------------------------

    def _system(
        self, rows: list[_Row]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Rows in the scaled coordinates ``w = z / scale`` and their right sides."""
        if not rows:
            return np.zeros((0, self.n_free)), np.zeros(0)
        a = np.array([r.a * self.scale for r in rows])
        return a, np.array([r.b for r in rows])

    def _project(
        self, z: NDArray[np.float64], rows: list[_Row]
    ) -> NDArray[np.float64] | None:
        """Project onto the held set (nearest in ``w``); ``None`` outside the box."""
        a, b = self._system(rows)
        w = z / self.scale
        if len(rows):
            w = w - np.linalg.pinv(a) @ (a @ w - b)
        z_new = w * self.scale
        return z_new if self._inside(z_new) else None

    def _independent(self, rows: list[_Row], new: _Row) -> bool:
        if not rows:
            return bool(np.linalg.norm(new.a * self.scale) > 0)
        a, _ = self._system(rows)
        v = new.a * self.scale
        resid = v - a.T @ np.linalg.lstsq(a.T, v, rcond=None)[0]
        return bool(np.linalg.norm(resid) > 1e-9 * np.linalg.norm(v))

    def _hold(
        self,
        z: NDArray[np.float64],
        held: dict[str, _Row],
        blocked: set[str],
        candidates: list[_Row],
    ) -> NDArray[np.float64]:
        """Add the candidate rows that can be held, projecting ``z`` onto the set."""
        for row in candidates:
            if row.key in held or row.key in blocked:
                continue
            if not self._independent(list(held.values()), row):
                blocked.add(row.key)
                continue
            trial = [*held.values(), row]
            moved = self._project(z, trial)
            if moved is None or self._eval(moved) is None:
                blocked.add(row.key)
                continue
            held[row.key] = row
            z = moved
        return z

    def _reached(
        self,
        z: NDArray[np.float64],
        held: dict[str, _Row],
        blocked: set[str],
        *,
        crawling: bool = False,
    ) -> list[_Row]:
        ev = self._eval(z)
        rows = self._kink_rows(z)
        if ev is not None:
            rows += self._bound_rows(z, ev, crawling=crawling)
        return [r for r in rows if r.key not in held and r.key not in blocked]

    # -- the Newton method on the free directions -----------------------------

    def _newton(
        self, z: NDArray[np.float64], held: dict[str, _Row]
    ) -> tuple[NDArray[np.float64], int]:
        a, _ = self._system(list(held.values()))
        basis = _null(a, self.n_free)
        if basis.shape[1] == 0:
            return z, 0
        scale = self.scale
        w0 = z / scale

        def point(y: NDArray[np.float64]) -> NDArray[np.float64]:
            return scale * (w0 + basis @ y)

        def fun(y: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            zz = point(y)
            ev = self._eval(zz) if self._inside(zz) else None
            if ev is None:
                return _WALL, np.zeros(len(y))
            return ev.nll, basis.T @ (scale * ev.gz)

        def hess(y: NDArray[np.float64]) -> NDArray[np.float64]:
            zz = point(y)
            ev = self._eval(zz) if self._inside(zz) else None
            if ev is None:
                return np.eye(len(y))
            hw = self._hessian(zz, ev) * np.outer(scale, scale)
            return basis.T @ hw @ basis

        y0 = np.zeros(basis.shape[1])
        try:
            result = scipy.optimize.minimize(
                fun,
                y0,
                jac=True,
                hess=hess,
                method="trust-exact",
                options={
                    "gtol": 1e-3,
                    "maxiter": _INNER_ITER,
                    "initial_trust_radius": 0.1,
                },
            )
        except (
            ValueError,
            FloatingPointError,
            np.linalg.LinAlgError,
            UnboundLocalError,
        ) as exc:
            logger.debug("finish: Newton step failed: %s", exc)
            return z, 0
        z_new = np.clip(point(result.x), self.floor_lo, self.floor_hi)
        if self._eval(z_new) is None:
            return z, 0
        return z_new, int(getattr(result, "nit", 0))

    def _reduced_state(
        self, z: NDArray[np.float64], held: dict[str, _Row]
    ) -> tuple[float, float, float]:
        """Newton decrement, smallest relative eigenvalue and gradient norm."""
        ev = self._eval(z)
        if ev is None:
            return float("inf"), float("-inf"), float("inf")
        a, _ = self._system(list(held.values()))
        basis = _null(a, self.n_free)
        if basis.shape[1] == 0:
            return 0.0, float("inf"), 0.0
        g = basis.T @ (self.scale * ev.gz)
        h = basis.T @ (self._hessian(z, ev) * np.outer(self.scale, self.scale)) @ basis
        h = 0.5 * (h + h.T)
        eig, vec = np.linalg.eigh(h)
        top = max(1.0, float(np.max(np.abs(eig))))
        gv = vec.T @ g
        decrement = 0.5 * float(np.sum(gv**2 / np.maximum(eig, _FLAT * top)))
        return decrement, float(eig[0]) / top, float(np.linalg.norm(g))

    def _release(
        self,
        z: NDArray[np.float64],
        held: dict[str, _Row],
        nll: float,
    ) -> tuple[str, NDArray[np.float64]] | None:
        """Find the held row off which the likelihood rises most, and step off it."""
        rows = list(held.values())
        if not rows:
            return None
        a, _ = self._system(rows)
        inverse = np.linalg.pinv(a)
        best: tuple[float, str, NDArray[np.float64]] | None = None
        for j, row in enumerate(rows):
            u = inverse[:, j]
            u = u / np.max(np.abs(u))
            if row.kind == "kink":
                signs = (1.0, -1.0)
            else:
                signs = (1.0,) if row.kind == "lower" else (-1.0,)
            for sign in signs:
                trial = z + sign * _STEP * self.scale * u
                value = self._nll(trial)
                if nll - value > RISE_TOL and (best is None or nll - value > best[0]):
                    best = (nll - value, row.key, trial)
        return None if best is None else (best[1], best[2])

    # -- the finish ------------------------------------------------------------

    def _prepare(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        """Set the scales and the floors from the starting rates; return the start."""
        pos = np.abs(z[np.isfinite(z)])
        typical = float(np.median(pos)) if pos.size else 0.0
        self.delta = BOUND_FLOOR * (typical if typical > 0 else 1.0)
        self.floor_lo = self.lo + self.delta
        self.floor_hi = self.hi - self.delta
        self.scale = np.maximum(np.abs(z), 1e-2 * max(typical, 1e-12))
        self.n_evals = 0
        self._cache = None
        return np.clip(z, self.floor_lo, self.floor_hi)

    def _advance(self, run: "_Run") -> bool:
        """Run one round of the finish; ``True`` when it is over.

        A round holds what the last one found, runs Newton's method on the free
        directions, and looks for new kinks and bounds.
        Newton's method is *crawling* when the gain it made is less than the
        gain it still predicts (the decrement): a wall it cannot cross, such as
        a bound, is the cause, so the bounds that its Newton steps would cross
        are held too.
        """
        run.z = self._hold(run.z, run.held, run.blocked, run.pending)
        start = self._eval(run.z)
        run.z, nit = self._newton(run.z, run.held)
        run.n_iter += nit
        ev = self._eval(run.z)
        if ev is None or start is None:
            return True
        if ev.nll < run.best_nll:
            run.best_z, run.best_nll = run.z.copy(), ev.nll
        run.last = ev.nll
        decrement, eig, gnorm = self._reduced_state(run.z, run.held)
        crawling = decrement >= DECREMENT_TOL and start.nll - ev.nll < decrement
        run.pending = self._reached(run.z, run.held, run.blocked, crawling=crawling)
        if run.pending:
            run.stale = 0
            return False
        logger.debug(
            "finish: nll %.6f decrement %.3g min eig %.3g |g| %.3g held %s",
            ev.nll,
            decrement,
            eig,
            gnorm,
            list(run.held),
        )
        if decrement < DECREMENT_TOL and eig >= -EIG_TOL:
            moved = self._release(run.z, run.held, ev.nll)
            if moved is None:
                run.converged = True
                return True
            key, run.z = moved
            run.blocked.add(key)
            run.held.pop(key)
            run.stale = 0
            return False
        run.stale = run.stale + 1 if run.progress - ev.nll < 1e-9 else 0
        run.progress = ev.nll
        return run.stale >= _STALE_ROUNDS

    def run(self, x0: NDArray[np.float64], nll0: float) -> FinishOutcome | None:
        """Finish from ``x0`` (see :func:`make_finisher`)."""
        z = self._prepare(self._natural(x0))
        ev = self._eval(z)
        if ev is None:
            return None
        run = _Run(z, ev.nll)
        run.pending = self._reached(z, run.held, run.blocked)
        for _ in range(_MAX_ROUNDS):
            if self._advance(run):
                break
        # Report the last point if it converged and is the best seen.
        converged = run.converged and run.last <= run.best_nll + 1e-9
        if not converged:
            run.z = run.best_z
        if run.best_nll > nll0 + NO_LOSS:
            return None
        ev = self._eval(run.z)
        if ev is None:
            return None
        _, _, grad_norm = self._reduced_state(run.z, run.held if converged else {})
        held = list(run.held.values()) if converged else []
        return FinishOutcome(
            x=self._to_x(np.clip(run.z, self.floor_lo, self.floor_hi)),
            nll=ev.nll,
            grad_norm=grad_norm,
            n_iter=run.n_iter,
            n_evals=self.n_evals,
            converged=converged,
            kinks=tuple(r.key for r in held if r.kind == "kink"),
            bounds=tuple(r.key for r in held if r.kind != "kink"),
            message=FINISH_TEST if converged else "finish: did not converge",
        )


def make_finisher(
    problem: Any, model: BirthDeathModel, *, penalty: float
) -> Callable[[NDArray[np.float64], float], FinishOutcome | None] | None:
    """Build the finish of a prepared fit, or ``None`` if it does not apply.

    It applies when a birth or death rate is a ``pchip`` family (``kind ==
    "pchip"``, knot values named ``birth.knot<k>`` or ``death.knot<k>``) with at
    least three knots and every knot time fixed.
    Joint fits with free knot times take the ordinary path.

    Returns
    -------
    callable or None
        ``finish(x0, nll0)`` takes the optimiser's coordinates and negative
        log-likelihood of the stalled fit and returns a :class:`FinishOutcome`,
        or ``None`` if the finish found nothing at least as good.
    """
    pchips = _pchip_rates(model, problem.compiled)
    if not pchips or problem.compiled.n_free == 0:
        return None
    finisher = _Finisher(problem, model, penalty, pchips)
    return finisher.run
