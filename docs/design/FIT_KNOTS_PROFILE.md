# Where `fit_knots` spends its time

This note profiles the free-knot search on spline rate models
and names the costs that dominate it.
The measurements use `scripts/profile_fit_knots.py`
(and `scripts/profile_fit_knots.slurm` for one method per array task)
on two cases, A and B, exported from applications that fit a ladder of models,
one model per number of knots.

## Cases

| Case | Model | Data | Start |
|---|---|---|---|
| A: `cubic_natural`, $k = 3$ | natural cubic spline birth, logistic death with floor, 3 free knots | one group, date ranges | the ladder's forward-pass seeds: the $k-1$ spline fit and the $k$ piecewise-linear fit |
| B: `pchip`, $k = 4$ | pchip birth, scaled death curve, 4 knots | several groups | the ladder's own fit of this model, insertion scan included |

Re-evaluating each stored optimum from the exported case
reproduces the stored log-likelihood to within $10^{-10}$.

## Cost of one likelihood evaluation

Median times on a workstation, case A data, $k = 3$, 32 Gauss–Legendre nodes per segment:

| Birth kind | nll | value and gradient | Hessian, `fwd-fwd` | Hessian, `fwd-rev` |
|---|---|---|---|---|
| pl | 2.4–4.2 ms | 5–8 ms | 138–145 ms | 41 ms |
| pchip | 2.4–4.2 ms | 5–8 ms | 606–715 ms | 100 ms |
| cubic_natural | 2.4–4.2 ms | 5–8 ms | 419 ms | |
| cubic_clamped | 2.4–4.2 ms | 5–8 ms | 641–891 ms | 101 ms |

The value and the gradient cost the same for every kind;
the gap between pchip and pl is entirely in the Hessian.
`hessian_mode="fwd-rev"` gives the same Hessian
(relative difference at most $3 \times 10^{-9}$; $4 \times 10^{-5}$ for the clamped spline on a scale of $10^8$)
at a quarter to a sixth of the cost, after a first call of 7–17 s to compile.
Eight quadrature nodes per segment change the log-likelihood by at most $5 \times 10^{-9}$
and make the Hessian a further 2–4 times cheaper.

## One search, by method

Each run is one `fit_knots` call with one method on case A, on one cluster core.

| Method | Wall | Inner fits | Profile evaluations | Failed | Newton iterations | Constrained post-step | Compile | Search ℓ | Final ℓ |
|---|---|---|---|---|---|---|---|---|---|
| brent | 802 s | 112 | 271 | 73 | 1 777 | 195 s (3 runs) | 42 s | −23 459.46 | −23 459.46 |
| grid-newton | 2 651 s | 58 | 217 | 84 | 4 355 | 736 s (6 runs) | 54 s | −23 412.26 | −23 327.24 |
| de-profile | 4 563 s | 207 | 774 | 257 | 19 391 | 198 s (3 runs) | 43 s | −23 387.46 | −23 276.92 |

The stored optimum is −23 270.47.
Inner fits account for 89%, 86% and 93% of the wall time;
the final fixed-knot fit and its polish take the rest.
Compilation is 1–5% of the wall time:
the jitted objective is cached across knot placements, and recompilation is not a cost.

Three findings follow.

1. **Fixed-knot profile fits stall at the non-negativity guard.**
   Profile fits run without the constrained post-step.
   In the de-profile run 200 of 204 such fits end at the guard,
   with a median of 95 Newton iterations and 19 s each,
   and only 4 converge.
   The search therefore compares unconverged values:
   the final fit at the chosen knots, which runs the constrained post-step,
   is 85–110 log-likelihood units above the search value.
2. **Joint fits leave the feasible region.**
   `FreeKnots` gives each knot its own interval transform over the shared range,
   and the minimum spacing is checked only after a fit.
   The joint rate-and-knot fits drift towards knots closer than the minimum spacing
   (three knots within 30–80 years of each other)
   and are then rejected.
   None of the joint fits converges; together they take 8–43% of the wall time.
3. **Brent starts from the model's own knots, not from the seeds.**
   Its coordinate searches begin at the knot times the model was built with,
   so the seeded starts reach it only through the joint fits.
   On case A it ends 189 units below the stored optimum.

Because of 1 and 2,
which placement a search returns depends on where an unconverged fit stops.
A one-sweep brent run on a workstation ended at −23 249.65
with the default Hessian and at −23 474.39 with `fwd-rev`,
although the two Hessians agree to $10^{-9}$.

## One fit of case B

One ladder fit at $k = 4$, insertion scan included, on one cluster core:

| Part | Fits | Wall | Share |
|---|---|---|---|
| Insertion scan | 21 trial fits | 914 s | 10% |
| `fit_knots` (grid-newton) | 144 | 8 220 s | 90% |
| Total | 165 | 9 136 s | |

It reproduces the stored optimum (−5 314.2038) exactly.
The free-knot search, not the scan, is the cost to cut.

## What the ladder adds

The stored record of case A took about 10 h;
one `thorough` call, which runs the three methods in parallel, takes as long as de-profile, about 76 min.
The ladder calls the search repeatedly
(forward pass, insertion seeds, restarts, up to three sweeps),
and a sweep repeats while the log-likelihood improves by more than $10^{-3}$.

## Targets

In order of expected gain:

1. Fixed-knot profile fits that stop at the guard
   (or take the constrained step) instead of running to the iteration limit.
2. Joint fits whose knot parametrisation keeps the minimum spacing
   (ordered gaps of at least the minimum spacing plus positive increments).
3. `hessian_mode="fwd-rev"` and fewer quadrature nodes, for 2.4–4.6 times faster Newton steps.
4. Brent started from the best seeded placement.
5. Coarser stopping rules in the ladders: a sweep only for a gain above 0.05 that also moves a knot by more than 2 years.
