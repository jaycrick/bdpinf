# Where `fit_knots` spends its time

This note profiles the free-knot search on spline rate models
and names the costs that dominate it.
The measurements use `scripts/profile_fit_knots.py`
(and `scripts/profile_fit_knots.slurm` for one method per array task)
on two cases, A and B, exported from applications that fit a ladder of models,
one model per number of knots.

## Cases

  | Case                        | Model                                                               | Data                   | Start                                                                                    |
  | --------------------------- | ------------------------------------------------------------------- | ---------------------- | ---------------------------------------------------------------------------------------- |
  | A: `cubic_natural`, $k = 3$ | natural cubic spline birth, logistic death with floor, 3 free knots | one group, date ranges | the ladder's forward-pass seeds: the $k - 1$ spline fit and the $k$ piecewise-linear fit |
  | B: `pchip`, $k = 4$         | pchip birth, scaled death curve, 4 knots                            | several groups         | the ladder's own fit of this model, insertion scan included                              |

Re-evaluating each stored optimum from the exported case
reproduces the stored log-likelihood to within $10^{-10}$.

## Cost of one likelihood evaluation

Median times on a workstation, case A data, $k = 3$, 32 Gauss--Legendre nodes per segment:

  | Birth kind    | nll        | value and gradient | Hessian, `fwd-fwd` | Hessian, `fwd-rev` |
  | ------------- | ---------- | ------------------ | ------------------ | ------------------ |
  | pl            | 2.4–4.2 ms | 5–8 ms             | 138–145 ms         | 41 ms              |
  | pchip         | 2.4–4.2 ms | 5–8 ms             | 606–715 ms         | 100 ms             |
  | cubic_natural | 2.4–4.2 ms | 5–8 ms             | 419 ms             |                    |
  | cubic_clamped | 2.4–4.2 ms | 5–8 ms             | 641–891 ms         | 101 ms             |

The value and the gradient cost the same for every kind;
the gap between pchip and pl is entirely in the Hessian.
`hessian_mode="fwd-rev"` gives the same Hessian
(relative difference at most $3 \times 10^{-9}$; $4 \times 10^{-5}$ for the clamped spline on a scale of $10^8$)
at a quarter to a sixth of the cost, after a first call of 7--17 s to compile.
On these cases eight quadrature nodes per segment change the log-likelihood by at most $5 \times 10^{-9}$
and make the Hessian a further 2--4 times cheaper;
the next section shows a case where they do not suffice.

## Quadrature nodes

Each cell gives the absolute log-likelihood difference from 32 nodes per segment
and the largest absolute gradient difference,
at the warm start of the case (synthetic cases: after two Newton steps).
The synthetic cases have three epochs and four groups;
"both rates" splines the death rate with the same kind as the birth rate,
and the logistic case has a logistic death rate with floor 0.005 and a piecewise-constant birth rate.
The case A rows are four benchmark fits, one per birth kind, with $k = 3$ free knots.

  | Case                                  | 8 nodes        | 12 nodes      | 16 nodes      |
  | ------------------------------------- | -------------- | ------------- | ------------- |
  | synthetic, pl                         | 0e+00 / 8e-14  | 1e-13 / 6e-16 | 0e+00 / 9e-15 |
  | synthetic, pchip                      | 5e-13 / 2e-12  | 6e-14 / 2e-14 | 6e-14 / 2e-14 |
  | synthetic, pchip (both rates)         | 2e-11 / 1e-10  | 6e-14 / 5e-14 | 0e+00 / 4e-14 |
  | synthetic, cubic_natural              | 1e-13 / 2e-14  | 0e+00 / 7e-15 | 0e+00 / 1e-14 |
  | synthetic, cubic_natural (both rates) | 1e-13 / 8e-13  | 6e-14 / 2e-15 | 6e-14 / 2e-14 |
  | synthetic, cubic_clamped              | 2e-13 / 8e-12  | 0e+00 / 2e-14 | 6e-14 / 4e-14 |
  | synthetic, cubic_clamped (both rates) | 5e-12 / 1e-09  | 0e+00 / 9e-14 | 0e+00 / 3e-13 |
  | synthetic, quadratic                  | 1e-13 / 3e-14  | 6e-14 / 4e-14 | 6e-14 / 4e-14 |
  | synthetic, quadratic (both rates)     | 6e-14 / 1e-11  | 6e-14 / 9e-14 | 0e+00 / 3e-13 |
  | synthetic, cubic_hermite              | 1e-11 / 2e-10  | 0e+00 / 1e-14 | 0e+00 / 1e-14 |
  | synthetic, cubic_hermite (both rates) | 6e-14 / 2e-13  | 0e+00 / 3e-13 | 0e+00 / 5e-13 |
  | synthetic, logistic death             | 2e-10 / 3e-08  | 0e+00 / 2e-12 | 0e+00 / 5e-13 |
  | A, pl                                 | 9e-11 / 8e-10  | 4e-12 / 3e-10 | 4e-12 / 3e-10 |
  | A, pchip                              | 5e-09 / 2e-08  | 7e-12 / 3e-10 | 2e-11 / 3e-10 |
  | A, cubic_natural                      | 2e-09 / 2e-08  | 1e-10 / 7e-09 | 8e-11 / 8e-09 |
  | A, cubic_clamped                      | 4e-09 / 2e-07  | 1e-10 / 2e-07 | 9e-11 / 1e-07 |
  | B, pchip, k = 4                       | 5753.8 / 10200 | 7e-02 / 1e+03 | 2e-02 / 7e+02 |

On every case but the last, 8 nodes already change the log-likelihood by less than $10^{-8}$.
Case B spans 2 400 years with knots at least 50 years apart;
its error against 128 nodes is $4 \times 10^{-7}$ at 32 nodes
and $-9 \times 10^{-6}$, $-3 \times 10^{-4}$ and $-2 \times 10^{-2}$ at 28, 24 and 16 nodes.
Against 32 nodes, 30 nodes differ by $9 \times 10^{-7}$ in log-likelihood and 7 in the gradient,
and 28 nodes by $9 \times 10^{-6}$ and 17.
The default stays at 32 nodes:
30 nodes only just meet a $10^{-6}$ bound on this case, and 28 do not.
Cases that do not need more can pass `n_nodes=8` to `fit` or `fit_knots`
for a Hessian two to three times cheaper.

`fit_knots` uses this by default.
Its profile and joint fits run at `search_nodes=8`, and the final fit and the polish at `n_nodes`.
It then re-evaluates the best fit of each method at `n_nodes`.
If any value differs from the search value by more than `node_tol` (0.05),
or two methods more than `node_tol` apart change order,
it logs a warning and reruns the search at `n_nodes`,
started from the placements and rates of the first search
(`KnotFitResult.node_fallback`).
A case like B above takes this path.

The default Hessian mode is `fwd-rev`.
At the defaults the Hessian takes about 25 ms for pl, 62 ms for pchip, 61 ms for cubic_natural and 67 ms for cubic_clamped
on the case A benchmark fits ($k = 3$, 9--11 free parameters).

## One search, by method

Each run is one `fit_knots` call with one method on case A, on one cluster core.

  | Method      | Wall    | Inner fits | Profile evaluations | Failed | Newton iterations | Constrained post-step | Compile | Search ℓ   | Final ℓ    |
  | ----------- | ------- | ---------- | ------------------- | ------ | ----------------- | --------------------- | ------- | ---------- | ---------- |
  | brent       | 802 s   | 112        | 271                 | 73     | 1 777             | 195 s (3 runs)        | 42 s    | −23 459.46 | −23 459.46 |
  | grid-newton | 2 651 s | 58         | 217                 | 84     | 4 355             | 736 s (6 runs)        | 54 s    | −23 412.26 | −23 327.24 |
  | de-profile  | 4 563 s | 207        | 774                 | 257    | 19 391            | 198 s (3 runs)        | 43 s    | −23 387.46 | −23 276.92 |

The stored optimum is −23 270.47.
Inner fits account for 89%, 86% and 93% of the wall time;
the final fixed-knot fit and its polish take the rest.
Compilation is 1--5% of the wall time:
the jitted objective is cached across knot placements, and recompilation is not a cost.

Three findings follow.

1. **Fixed-knot profile fits stall at the non-negativity guard.**
   Profile fits run without the constrained post-step.
   In the de-profile run 200 of 204 such fits end at the guard,
   with a median of 95 Newton iterations and 19 s each,
   and only 4 converge.
   The search therefore compares unconverged values:
   the final fit at the chosen knots, which runs the constrained post-step,
   is 85--110 log-likelihood units above the search value.
2. **Joint fits leave the feasible region.**
   `FreeKnots` gives each knot its own interval transform over the shared range,
   and the minimum spacing is checked only after a fit.
   The joint rate-and-knot fits drift towards knots closer than the minimum spacing
   (three knots within 30--80 years of each other)
   and are then rejected.
   None of the joint fits converges; together they take 8--43% of the wall time.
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

  | Part                      | Fits          | Wall    | Share |
  | ------------------------- | ------------- | ------- | ----- |
  | Insertion scan            | 21 trial fits | 914 s   | 10%   |
  | `fit_knots` (grid-newton) | 144           | 8 220 s | 90%   |
  | Total                     | 165           | 9 136 s |       |

It reproduces the stored optimum (−5 314.2038) exactly.
The free-knot search, not the scan, is the cost to cut.

## What the ladder adds

The stored record of case A took about 10 h;
one `thorough` call, which runs the three methods in parallel, takes as long as de-profile, about 76 min.
The ladder calls the search repeatedly
(forward pass, insertion seeds, restarts, up to three sweeps),
and a sweep repeats while the log-likelihood improves by more than $10^{-3}$.

## Production ladders on 0.12.0 and 0.13.0

Two applications refitted their full ladders on 0.12.0 and on 0.13.0.
The 0.13.0 runs also use the applications' own ladder changes
(cubic rungs started from repaired linear fits, a coarse insertion scan refined next to its best positions)
and knots at least 25 years apart (50 on 0.12.0);
the ladders and Slurm requests are otherwise the same.
The comparison is therefore of whole runs, not of bdpinf alone.

Application 1 fits four corpora, one Slurm task (8 cores) per birth kind.
Wall time per task, 0.12.0 → 0.13.0:

  | Corpus | pl           | cubic_natural | cubic_clamped | pchip         |
  | ------ | ------------ | ------------- | ------------- | ------------- |
  | 1      | 28 h → 7.2 h | 86 h → 10.4 h | 81 h → 10.5 h | 71 h → 9.0 h  |
  | 2      | 72 h → 6.3 h | 33 h → 8.2 h  | 26 h → 22.4 h | 5.8 h → 3.4 h |
  | 3      | → 0.5 h      | → 1.4 h       | → 25.8 h      | → 0.9 h       |
  | 4      | → 0.7 h      | → 3.0 h       | → 11.1 h      | → 2.1 h       |

Corpora 3 and 4 took 0.7--4.2 h per task on 0.12.0.
On 0.13.0 corpus 1's pl ladder goes to 10 knots (9 on 0.12.0)
and corpus 2's cubic_clamped ladder to 5 (3 on 0.12.0);
the other ladders cover the same knot counts.
The longest task takes about 1.1 days on 0.13.0 and 3.6 days on 0.12.0,
and on 0.13.0 the slowest tasks are cubic_clamped.
There `thorough` de-profile runs the constrained post-step for every candidate placement
of a spline that can dip below zero;
one sweep at $k = 3$ on corpus 3 takes about 10.6 h.

Application 2 fits a ladder of birth kinds and death models with up to 7 knots,
then refits the best few models with `thorough`.
The two runs share the same 75 ladder fits with at most 5 knots:

  | Part                                    | 0.12.0  | 0.13.0 |
  | --------------------------------------- | ------- | ------ |
  | Ladder fits, $k \le 5$ (stored, summed) | 202.5 h | 90.5 h |
  | of which $k = 5$                        | 113.2 h | 35.6 h |
  | Refit, pchip, $k = 5$, flat death       | 26.6 h  | 4.5 h  |
  | Refit, pl, $k = 5$, scaled death        | 6.0 h   | 3.5 h  |
  | Refit, pl, $k = 5$, flat death          | 5.2 h   | 2.3 h  |

The 0.13.0 ladder fits at 6 and 7 knots add 130.4 h.

The faster runs do not lose fit quality.
In application 1 the fits the two runs share gain up to 47 log-likelihood units on 0.13.0,
and none loses more than 0.31.
In application 2, of the 70 fits the two runs share, 43 gain more than 0.05 and 6 lose more than 0.05;
four of those six sit at an upper bound on a rate.

## Stalled pchip fits

A fixed-knot `pchip` fit stalls on a kink of the slope formula (two neighbouring values equal, an end slope at zero or at three secants) or on a rate at a bound, where Newton's method on the log scale crawls.
`fit` finishes such fits in natural rates with the kinks and bounds held as linear constraints (`bdpinf.inference.pchip_finish`, `docs/spline_rates.qmd`).

Replay of every recorded fixed-knot placement from its recorded end point on a workstation
(case B, $k = 4$, 134 placements, 32 nodes;
case A data with a pchip birth rate, $k = 5$, 268 placements, 8 nodes),
by the cause at the recorded point:

  | Case | Cause            | Fits | Converged | Worst change in $\ell$ | Gain over 0.05 | Median gain | Wall (s) | Recorded wall (s) |
  | ---- | ---------------- | ---- | --------- | ---------------------- | -------------- | ----------- | -------- | ----------------- |
  | B    | converged before | 42   | 42        | 0                      | 0              | 0           | 29       | 610               |
  | B    | tie              | 29   | 29        | 0                      | 25             | 4.88        | 267      | 368               |
  | B    | end slope        | 10   | 10        | 0                      | 9              | 8.69        | 78       | 83                |
  | B    | bound            | 22   | 21        | 0                      | 0              | 0.006       | 325      | 843               |
  | B    | none             | 31   | 30        | 0                      | 10             | 0.011       | 464      | 1 067             |
  | B    | all              | 134  | 132       | $-2 \times 10^{-7}$    |                |             | 1 162    | 2 971             |
  | A    | converged before | 204  | 204       | 0                      | 0              | 0           | 33       | 474               |
  | A    | tie              | 39   | 35        | 0                      | 28             | 1.35        | 85       | 251               |
  | A    | end slope        | 15   | 15        | 0                      | 14             | 3.51        | 34       | 103               |
  | A    | bound            | 1    | 0         | 0                      | 1              | 0.66        | 4        | 4                 |
  | A    | none             | 9    | 1         | 0                      | 4              | 0.021       | 21       | 21                |
  | A    | all              | 268  | 255       | $-3.4 \times 10^{-6}$  |                |             | 177      | 853               |

No fit ends more than $10^{-4}$ below its recorded log-likelihood.
The 13 case A fits that do not converge all have a birth rate of 7 to 12 per year at year 0; the five best placements have none above 1.
At such rates 8 nodes are accurate at the optimum but not around it.

From a shared warm start instead of the recorded end point, against the L-BFGS-B and second trust-region stages:

  | Case | Fits | Converged | Converged without the finish | Better by over 0.05 | Worse by over 0.05 | Wall (s) | Wall without (s) |
  | ---- | ---- | --------- | ---------------------------- | ------------------- | ------------------ | -------- | ---------------- |
  | B    | 27   | 27        | 10                           | 6                   | 1 (0.16)           | 502      | 570              |
  | A    | 90   | 89        | 72                           | 19                  | 0                  | 117      | 95               |

The finish makes the profile values reliable; it does not make a single fit much faster.

## Targets

In order of expected gain:

1. Fixed-knot profile fits that stop at the guard
   (or take the constrained step) instead of running to the iteration limit.
2. Joint fits whose knot parametrisation keeps the minimum spacing
   (ordered gaps of at least the minimum spacing plus positive increments).
3. `hessian_mode="fwd-rev"`, for Newton steps about 2.4 times faster;
   fewer quadrature nodes only where the data allow (see above).
4. Brent started from the best seeded placement.
5. Coarser stopping rules in the ladders: a sweep only for a gain above 0.05 that also moves a knot by more than 2 years.
