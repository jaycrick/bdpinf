# Changelog

All notable changes to this project will be documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.13.0] - 2026-12-17

### Added

- `inference.knots.cross_kind_start`: natural parameters of a model of one rate kind from a fit of another (`cubic_natural` to `cubic_clamped` exactly; piecewise-linear to `pchip` or `cubic_natural` approximately), repaired so that no rate is negative.
- `inference.fit_knots`: `knot_tol` (resolution of the `"brent"` search, in knot-time units) and `ll_tol` (default 0.01; the sweeps of `"brent"` stop when a sweep gains less).
- `inference.fit_knots`: `search_nodes` (default 8) and `node_tol` (default 0.05).
  The profile and joint fits of the search use `search_nodes` quadrature nodes per segment; the final fit and polish use `n_nodes`.
  The best fit of each method is re-evaluated at `n_nodes`, and the search is rerun at `n_nodes` (with a logged warning and a `UserWarning`, since a log record alone is dropped when the application does not configure logging) if a value is off by more than `node_tol` or the methods rank differently.
  `KnotFitResult` gains `search_nodes` and `node_fallback`; `search_nodes=None` searches at `n_nodes`.
- `inference.fitting.log_likelihood_at`: log-likelihood at a parameter vector, sharing the jitted objective of `fit`.
- `inference.fit`: a `pchip` birth or death rate with fixed knot times that stalls on a kink (two neighbouring values equal, or an end slope at zero or at three secants) or a bound (zero, or the cap of an `interval` rate) is finished in natural rates with those held as linear constraints (`inference.pchip_finish`), instead of by the L-BFGS-B and second trust-region stages.
  `FitResult` gains `held_kinks`, `held_bounds` and `convergence_test`; `models.rate_functions.pchip_kink_rows` gives the equations.

### Changed

- `pyproject.toml`: bdsurv pinned to v0.13.0.
- `inference.Constraints`: a parameter on an `interval` transform (a capped rate) can be tied in an equality group if its bounds agree with its partners'; knot times (`tau<k>`) are still refused, now by name rather than by transform.
- `inference.fit_knots`: profile fits of spline rates stop Newton after ten iterations and finish on the constrained solver, so placements are compared at their constrained values rather than at unconverged ones.
- `inference.fit_knots`: joint fits of rates and knots use increasing knot times with `min_spacing` built in (piecewise-constant rates keep the plain form), so they no longer drift out of the feasible placements; `"brent"` starts from the best profiled start.
- `inference.fit` and `inference.fit_knots`: the default `hessian_mode` is `"fwd-rev"` (the same Hessian to 1e-8 relative, a quarter to a sixth of the run time for spline rates); `"fwd-fwd"` and `"fd-grad"` remain options.
- `models.math_populations`: `calculate_populations_log_pmf`, `population_geometric_parameter` and `calculate_populations_log_lik` always normalise and validate their inputs; the private `_skip_normalization` keyword is removed (jitted code uses `calculate_populations_log_lik_from_terms`).

## [0.12.0] - 2026-12-08

### Added

- `inference`: independent groups with shared rates.
  `log_likelihood_rates`, `fit`, `fit_knots`, `profile_likelihood_interval`, `profile_likelihood_curve`, `likelihood_surface` and `fit_bayesian` accept a sequence of `AgeData` and use the sum of the groups' log-likelihoods; groups of one kind are stacked and evaluated in one vectorised pass, so compilation does not grow with the number of groups.
  New `group_log_likelihoods` (shape `(G,)`) and `FitResult.group_log_likelihoods`.
  Results for a bare `AgeData` are unchanged.

### Changed

- Requires `bdsurv` 0.12.0, pinned exactly: the two libraries share version numbers.
- `inference.AgeData.from_groups` raises `ValueError` when given several groups with neither `is_ordered=True` nor `spine_ages`; pass a list of `AgeData`, one per group, for one marginalised spine per group.
- Altair is docs-only: `altair`, `vl-convert-python` and `itables` moved from the runtime dependencies to the `docs` dependency group (included in `dev`).
  All chart code moved from `visualization` to the private package `bdpinf._docs_plotting`, which `import bdpinf` never imports and which carries no stability promise.
- `analysis`: `age_density_frame` and `rate_frame` (module `analysis.age_density_frames`) return the tidy frames behind the rates-and-age-density panels; they are public and do not need Altair.
- `analysis.spike_detection.bootstrap_percentile_ci` and the consistency bands of the single-epoch notebooks use `scipy.stats.bootstrap(method="percentile")`; the intervals match the previous resampling loop within Monte Carlo error (`tests/test_bootstrap_equivalence.py`), but individual draws differ for a given seed.
- `analysis`: recovery-study internals (`has_ages_in_each_epoch`, `extract_alive_ages`, `sample_single_epoch_ages`, `simulate_zero_birth_second_epoch`, `fit_zero_birth_replicate`) are no longer exported from the package; import them from their modules.
  `sample_age_vector`, `fit_replicate` and `sample_nested_ages` in `analysis.asymptotic_consistency` are private.

### Fixed

- `inference.fitting.fit` and `inference.knots.fit_knots` are deterministic by default: `seed` defaults to `0` (it was `None`, which left the constrained post-step's retry perturbations unseeded), and `fit_knots` gives every inner `fit` call (profile, joint, final and polish fits) its own seed derived from its `seed` and the call's placement.
  Pass `seed=None` for fresh entropy.
- `inference.constrained.refine_constrained` allows up to 24 solve-polish rounds per start (was 8), so a fit that still improves every round on a slow wall problem reaches verification on every platform instead of stopping at a residual above the tolerance.

### Removed

- `visualization` (public package), including `save_chart`, `save_chart_html`, `display_svg`, `set_figure_dir`, `PTOLQUAL`, the figure manifest (`record_figure`, `prune_figures`, `scripts/prune_figures.sh`), `plot_creation_year_fit`, the Bayesian trace, prior-posterior and rate-band charts, `correlation_heatmap_chart`, `convergence_chart`, `rate_ci_panel` and the `save_multi_epoch_*` figures; `save_chart` no longer writes a figure manifest.
- `analysis.subset_fitting` (`DataSubset`, `SubsetFitResult`, `BayesianSubsetConfig`, `fit_subset`, `fit_subset_bayesian`, `fit_subsets_bayesian`).
- `analysis.latex_tables` (`LatexColumn`, `LatexRateRow`, `LatexParamGroup`, `MLE_COLUMNS`, `BAYESIAN_COLUMNS`, `rates_latex_table`, `crosstab_latex_table`, and the `subset_fits_*`, `bayesian_results_*` and `*_halflife_*` builders); `nt-manuscripts` owns the table builders it uses.

## [0.11.0] - 2026-12-07

### Added

- `models.math_general` / `models.math_nested`: `non_spine_log_density_and_spine_ratio` returns the non-spine log density and the closed-form log ratio $f^*/f = (\mathcal W(T) - 1)(I(T) - I(T - a))/(1 + I(T - a))$ in one pass.
- `models.math_general`: `log_cdf_kernels` returns the non-spine and spine cumulative functions of the range masses from one partial integral per point (using $G/E + H/E = 1 + I(T)$).

### Changed

- `models.math_age_masses`: `cdf_log_masses` (range masses under non piecewise-constant rates, so `AgeData.from_ranges` / `from_year_ranges` fits with spline or linear rates) uses `log_cdf_kernels`, halving the quadrature per range edge.
- `inference`: the unknown-spine likelihood uses the closed-form spine ratio instead of subtracting the two log densities.
  The ratio is finite where the birth rate is zero (it was NaN), and several ages at `T` with no spine get the continuous limit rather than the spine atom.

## [0.10.2] - 2026-12-03

### Fixed

- `models.math_general` / `models.math_age_masses`: with general (non piecewise-constant) rates and disasters, a birth time exactly on a disaster time mixed the values just before and just after it.
  A range edge exactly on a disaster age gave a wrong spine mass (a lower edge) or NaN (an upper edge) in `range_log_masses` / `cdf_log_masses`, and so in `fit` and `log_likelihood_rates` with `AgeData.from_ranges` data; `log_nested_w` was also wrong there.
  Every quantity now takes its value just before the disaster, as the piecewise-constant backend and the densities already did (#14).

## [0.10.1] - 2026-12-03

### Added

- `simulation`: `simulate_survival_splitting` passes `SplittingConfig.disasters` (new in `bdsurv` 0.10.1) to each conditioned process; the era-conditioned samplers (re-exported from `bdsurv`) take `disasters=`.
- `simulation`: `simulate_bdp_ages_from_distributions` and `simulate_bdp_ages_given_size` take `disasters=` (population size, spine atom and age densities with the disasters; rejection envelopes include both sides of each density jump); `BirthDeathProcess.from_age_samples` takes `disasters`.
- `analysis`: `FitModelConfig.disasters` adds known disasters to the model fitted by `fit_single_model`.
- The disasters validation notebook checks splitting and the contours given the population size or the ages against theory.

### Changed

- Requires `bdsurv` 0.10.1 (disasters in splitting, the conditioned contours and era conditioning).

## [0.10.0] - 2026-12-03

### Added

- `models.disasters`: known disasters (`Disasters(times, probabilities)`, the `bdsurv` type), at which each individual alive dies independently with the given probability.
  `nested_terms`, `terms_for`, the age-density, CDF, extinction and population functions and `log_likelihood_rates` take `disasters=`; both backends add the exact atom terms (a zero-length epoch per disaster, or `DeathWithDisasters` plus an atom segment in the quadrature backend).
- `inference`: `BirthDeathModel.with_disasters` (a `disasters` field) passes known disasters to `fit`, `fit_knots`, `profile_likelihood_interval`, `likelihood_surface` and the Bayesian model; their probabilities are not fitted.
- `simulation`: `simulate_birth_death`, `simulate_birth_death_lifespans`, `simulate_contour_given_survival` and `simulate_ages_from_rates` (and the range samplers) take `disasters=`; `BirthDeathProcess` stores them and uses them in `log_likelihood`.
- `inference`: `profile_likelihood_curve` returns the profile log-likelihood as a `ProfileCurve`, and `likelihood_surface` returns a two-parameter `LikelihoodSurface`; `StartSummary.params` records each start's natural-scale parameters.
- `visualization`: `profile_likelihood_chart` and `likelihood_surface_chart` (new module `likelihood_plots`).
- `analysis`: `fit_subsets_bayesian` takes `verbose` (default 0) and forwards it to `joblib.Parallel`.

### Changed

- Requires `bdsurv` 0.10.0 (disasters in its simulators).
- `visualization`: `save_multi_epoch_convergence_figure` now plots fits that did not converge (subtitle "Not converged") instead of skipping them; it still skips an empty history.
- `inference`: `FitMethod`, `FitResultMethod` and `KnotMethod` Literal types annotate `fit(method=...)`, `FitResult.method` and `KnotFitResult.method`.

## [0.9.1] - 2026-12-01

### Changed

- No code changes: README and citation metadata only.
- The Codecov badge in `README.md` now points at this repository's own coverage; it used another repository's badge token.
- `README.md` has a git3moji badge.
- `CITATION.cff` now gives the current version; it still said 0.8.4.

## [0.9.0] - 2026-11-27

### Removed

- All date-range KDE code moved to the `nt-manuscripts` application repo; there are no deprecation aliases.
  The removed modules are `analysis.date_density` (`date_range_density`, `explode_date_ranges`, `quantile_resample_dates`, `range_loo_log_likelihood`, `select_range_bandwidth`, `RangeBandwidthSelection`) and `analysis.bootstrap_date_density` (`bootstrap_quantile_resample_dates`, `bootstrap_target_ranges`, `bootstrap_epoch_counts`, `save_bootstrap_samples`, `load_bootstrap_samples`).
  `analysis.validation_helpers.boundary_corrected_kde_on_support` and `boundary_corrected_kde_at_zero` are removed too.
  `visualization.plot_date_range_kde_comparison` (module `visualization.date_distribution_plots`) is removed without a replacement; nothing used it.

### Added

- `models.rate_functions.LogisticRate(L, k, c, *, end_time, floor=0.0)`, the rate $f + L\,\sigma(k(t-c))$ with $k$ of either sign (a falling, defective logistic for $k<0$ and $f=0$), exact `integral` by stable softplus differences, jittable and differentiable, with `LogisticRate.with_floor(floor, L, k, c, end_time=...)`.
  Exported from `bdpinf.models`.
- `simulation.to_bdsurv_rate` maps `LogisticRate` to `bdsurv.LogisticHazard`, or to `bdsurv.SumHazard.with_floor` when it has a floor, so the forward and conditioned simulators accept it (pass `terminal_time`).
- `analysis.validation_helpers.density_histogram` (also in `bdpinf.analysis`): a density-normalised histogram of simulated ages, which replaces the KDE overlays in the validation notebooks.
- `05_parametric_hazard_shapes.qmd` has logistic scenarios (rising, falling defective, and with a floor) in its numerical checks.

### Changed

- `bdsurv` is pinned to `v0.9.0`.
  Its closed-form inversion for `QuadraticHazard` and `CubicHazard` changes seeded simulations of the spline rates at round-off.
- `simulation.forward.tree_to_birth_death_process` accepts smooth hazards without epochs (one epoch ending at the terminal time).
- The three simulation validation notebooks (`single_epoch/01`, `multi_epoch/01`, `survival_conditioned_simulation/01`) compare density-normalised histograms with the exact densities instead of KDEs.

## [0.8.5] - 2026-11-27

### Added

- `simulation.age_sampling.sample_ages_in_ranges_with_spine`: draws exact ages inside date ranges with the spine chosen first, with probability proportional to the ratio of its range's spine mass (atom at $T$ included) to its non-spine mass, and returns the ages with `spine_index`.
- `analysis.date_density.range_loo_log_likelihood` and `select_range_bandwidth` (with `RangeBandwidthSelection`): choose the date-range KDE bandwidth by leave-one-out range likelihood, in closed form with the Gaussian CDF, per source and shared, with `leave_out="identical"` for tied ranges.
- `bandwidth` option (absolute kernel standard deviation) on `analysis.date_density.date_range_density` and `analysis.validation_helpers.boundary_corrected_kde_on_support`; `None` keeps Scott's rule.

### Fixed

- `bdpinf.__version__` reported 0.6.0; it now matches the package version.

## [0.8.4] - 2026-11-24

### Fixed

- `inference.fitting.fit` and `fit_knots` could fail with `UnboundLocalError: cannot access local variable 'p'`: scipy's `trust-exact` leaves `p` unbound when every Cholesky factorisation fails on an ill-conditioned indefinite Hessian.
  The start now treats this as a failed attempt and falls back to L-BFGS-B.

## [0.8.3] - 2026-11-24

### Fixed

- `inference.fitting.fit` crashed (`ValueError: array must not contain infs or NaNs`) for a clamped spline on the wall: SLSQP let a log coordinate at its transform bound drift to -150 (a rate of 1e-67), where the likelihood is finite but its gradient is NaN.
  The SLSQP solve now has a box on the log and interval coordinates (8 beyond the transform-bound threshold).
  `verify_kkt` and `kkt_polish` treat a non-finite gradient, Jacobian or Hessian as unverified, `refine_constrained` moves on to its retry starts, and any exception in the post-step makes `fit` keep the plain result and log a warning.
- `at_guard` was true for every D15 `pchip` fit: `pchip` is non-negative by construction, so it no longer takes part in the wall constraints (its zero end slope is not a binding constraint).
- The constrained solve repeats SLSQP and the KKT polish from the previous point (at most 8 rounds) and first moves an SLSQP point that stopped just inside the margin back onto it, so ill-conditioned wall optima now verify.

## [0.8.2] - 2026-11-24

### Added

- `inference.constrained` (new module): constrained maximum likelihood for spline rates on the non-negativity wall (`wall_constraints`, `project_feasible`, `solve_slsqp`, `kkt_polish`, `verify_kkt`, `refine_constrained`).
- `models.rate_functions.PiecewiseCubicRate.nonneg_margins` and `PiecewiseQuadraticRate.nonneg_margins` (with `nonneg_margin_labels`): smooth, jittable quantities that are all non-negative exactly when the rate is, with a `pinned_zero` option for knots fixed at zero (one-sided slope conditions instead of the value).
- `inference.fitting.FitResult` fields `at_guard`, `kkt_residual`, `reduced_hessian_min_eig`, `active_constraints` and `constrained_optimum` (defaults keep existing construction working; all are in `to_dict`), and `KnotFitResult` properties `converged`, `at_guard`, `constrained_optimum`, `kkt_residual`.

### Fixed

- `inference.fitting.fit` for spline rates: an optimum on the non-negativity wall (end slope under a fixed zero at `T`, or an interior tangency) no longer ends unconverged and below the constrained optimum; a constrained solve with KKT verification follows the best start (`constrained=False` switches it off), and the result is strictly feasible, so re-evaluating it from saved parameters is finite.
  `at_interior_optimum` is false when the guard is active.
  `fit_knots` runs the step in its final fit and in every joint fit that competes for the final choice, not in the profile fits.
  Linear and constant models are unchanged.

## [0.8.1] - 2026-11-24

### Fixed

- `models.rate_functions.PiecewiseQuadraticRate.spline` (and so `SplineModel.build` for `kind="quadratic"`) no longer raises for a rate that dips below zero; the likelihood guard returns `-inf` instead, as for the cubic families, so `fit_bayesian` no longer crashes in NumPyro's initial trace at a random prior draw.
  `PiecewiseQuadraticRate.__post_init__` now checks finiteness and shape only, so direct construction and pytree unflattening never raise for a dip either; only `continuous` and `from_linear` still check non-negativity.

## [0.8.0] - 2026-11-20

### Added

- `models.rate_functions.PiecewiseCubicRate` (cubic Hermite per epoch, with exact integral, `min_values()` and the `hermite`, `natural_spline`, `clamped_spline` and `pchip` constructors) and `PiecewiseQuadraticRate.min_values()`.
- `inference.rate_models.SplineModel` and `BirthDeathModel.spline`: quadratic, cubic (natural, clamped, Hermite) and PCHIP rate families through values at the knots, with slope parameters scaled by `T`.
- `log_likelihood_rates` returns `-inf` for a rate that exposes `min_values()` and is negative anywhere (the non-negativity guard for the spline families).
- `BirthDeathModel.n_free(constraints)`: the number of free unconstrained coordinates, for AIC and BIC.
- `simulation.to_bdsurv_rate`: spline rates are simulated through `bdsurv.PiecewiseHazard.from_polynomials` (needs `bdsurv` 0.8.0).
- `inference.knots.fit_knots`: `starts` and `start_rates` (extra free-knot placements, profiled and joint-polished in every method, never beaten by the result), search effort that scales with the number of free knots (`n_candidates`, new `n_polish`, DE generations; unchanged for one or two knots), and `KnotFitResult` fields recording the effort and the multimodality diagnostics `n_distinct_optima` and `runner_up_gap`.
- `inference.knots.neighbour_placements` and `nested_start`: placements from a fit with one knot more or fewer, and the natural parameters that reproduce a lower fit on refined knots.
- `inference.selection` (`effective_df`, `information_criteria`): AIC, AICc and BIC with a knot cost per searched knot.

## [0.7.0] --- 2026-11-20

### Added

- `inference.likelihood.range_bounds` (exported from `bdpinf.inference`): per-row `[lower, upper)` creation-year interval of each `[early, late]` range, clipped to the support and aligned with the input rows (no merging or reordering).
- `inference.knots.place_knots` and `inference.knots.evenly_spaced_knots` (exported from `bdpinf.inference`): sort starting knots into the support and push them at least `min_spacing` apart, optionally keeping a `margin` from each end.

### Changed

- `AgeData.from_year_ranges` now computes its bounds with `range_bounds`; the output is unchanged.
- `simulation`: `bdsurv` moves to 0.7.0 (`tag = "v0.7.0"` in `[tool.uv.sources]`; the dependency floor is `bdsurv>=0.7.0`).

## [0.6.0] --- 2026-11-19

### Changed

- The GitHub repository is now public, so bdpinf installs over HTTPS with no credentials;
  downstream projects should pin it by release tag (`bdpinf = { git = "https://github.com/jaycrick/bdpinf", tag = "v0.6.0" }`), as the README now shows.
- `uv.lock`: every locked dependency is upgraded (among them JAX 0.11.1, NumPyro 0.22.0, SciPy 1.18.1, pandas 3.1.1, Altair 6.3.0).
  Fits agree with 0.5.0 to about 1e-8 relative; the two-knot `fit_knots` Brent search now takes a different path and reaches a higher likelihood on the pinned test case.
- `simulation`: `bdsurv` moves to 0.6.0, installed from its now-public GitHub repository over HTTPS and pinned by release tag (`tag = "v0.6.0"` in `[tool.uv.sources]`) instead of by commit over SSH; the dependency floor is `bdsurv>=0.6.0`.

## [0.5.0] --- 2026-11-17

### Added

- `models.rate_functions`: parametric rate functions `PowerRate` (with `weibull` and `rayleigh` constructors), `LogLogisticRate` and `LomaxRate`, a `PiecewiseExponentialRate.gompertz(a, b, end_time)` constructor, and `PiecewiseRate`, which glues any rate functions together epoch by epoch in local time.
  Rates singular at 0 list geometric breakpoints so the Gauss-Legendre quadrature resolves them.
- `qmd_scripts/validation/time_varying_rates/05_parametric_hazard_shapes.qmd`: vignette of spine and non-spine age densities for Weibull, Rayleigh, Gompertz, log-logistic, Lomax, quadratic and piecewise birth and death rates, with mass and `scipy` quadrature checks.
- `models.rate_functions`: three new `RateFunction` families with exact integrals, `PiecewiseExponentialRate` (linear on the log scale), `PiecewiseQuadraticRate` (values at epoch start, midpoint and end, with `continuous`, `spline` and `from_linear` constructors) and `SinusoidalRate` (its breakpoints are the interior half-periods, so quadrature resolves each oscillation); all are exported from `bdpinf.models`.

### Changed

- `simulation.simulator`: the rejection sampler's density envelope is computed once per batch with one vectorised call instead of once per sample; seeded draws are unchanged.

### Changed (breaking)

`bdsurv` is now 0.5.0, which unifies its public API, and `bdpinf`'s simulation names follow it.
There are no aliases for the old names.

- `models.math_populations`, `inference`, `process`: `condition_on_survival=True` with `initial_population > 1` now raises `ValueError`, through one shared `check_conditioning(initial_population, condition_on_survival)`.
  The conditioning is derived only for one initial individual, and this combination previously returned the `initial_population=1` count term silently, whatever the value.
  `log_likelihood`, `log_likelihood_rates`, `fit`, `fit_bayesian`, `BirthDeathProcess.log_likelihood` and the `calculate_populations_log_lik*` functions are affected; pass `condition_on_survival=False` for a process started from more than one individual (values with conditioning off are unchanged).
- `simulation`: the `bdsurv` pin moves to 0.5.0 (`176e9a1`); the dependency floor is `bdsurv>=0.5.0`.
- `simulation`: every simulator still returns `BirthDeathProcess`, through one shared converter from `bdsurv.SimulatedTree`.
  When both rates are piecewise constant on the same epochs the process stores the per-epoch rates and epoch end times;
  otherwise (linear rates, or constant rates on different epochs) it stores no per-epoch rates and its epochs are the sorted union of the two rates' epoch end times.
- `inference`: the rate-model families are renamed, ending the clash with the `bdsurv` rate objects `PiecewiseConstant` and `PiecewiseLinear`.
  The `BirthDeathModel.piecewise_constant(...)` and `.piecewise_linear(...)` constructors keep their names.
- `analysis.multi_epoch_recovery`: options are keyword-only.
  `run_two_rate_replicate(..., *, fit_config)`,
  `run_single_rate_replicate(..., time_span, *, fit_times, fit_config)` and
  `run_zero_birth_replicate(..., death_rate, *, times, fit_config, param_constraints)`.
- `visualization.plotting`: `compute_consistency_bands(summary_df, results_df, regime_configs, bootstrap_samples, seed, *, parameter_name, true_rate_key, x="T")` and
  `plot_parameter_consistency(..., seed, *, parameter_name, true_rate_key, title, x="T", log_x=True)` take their column and label options by keyword;
  `save_multi_epoch_birth_time_figure(case_name, result, epochs, birth_years, times, *, output_slug, ...)` takes `output_slug` by keyword.
- `analysis.latex_tables`: `subset_fits_latex_by_epoch`, `subset_fits_latex_by_subset`, `bayesian_results_latex_by_epoch` and `bayesian_results_latex_by_subset` no longer accept `entity_noun`.
  It never reached their captions;
  the half-life table functions still use it.
- `analysis.subset_fitting`, `analysis.validation_helpers`, `visualization`: the batch and best-effort helpers no longer turn programming errors into failed results or logged warnings.
  `fit_subset`, `fit_subset_bayesian` and `fit_single_model` catch only the failures a fit is expected to end in (`ValueError`, `RuntimeError`, `FloatingPointError`, `LinAlgError`);
  the overlay in `plot_creation_year_fit` and `save_multi_epoch_birth_time_figure` is skipped only for `ValueError` and `FloatingPointError`,
  and font registration is skipped only for `OSError` and `ValueError`.
  A `TypeError` (for example an unknown keyword passed on to `fit`) now propagates.
- Seeded simulation output differs from earlier releases for every simulator, because `bdsurv` 0.5.0 spawns its child generators differently.
  Invalid inputs (NaN or infinite rates and times, and so on) now raise `ValueError`.

  | Old                                                                                                        | New                                                                                                                                           |
  | ---------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
  | `simulation.simulate_birth_death_process(birth_rates, death_rates, times, ...)`                            | `simulation.simulate_birth_death(birth_rate, death_rate, terminal_time=None, random_seed=None, *, ensure_non_extinct=False, max_retries=100)` |
  | `simulation.simulate_birth_death_linear(birth_rate, death_rate, ...)`                                      | `simulation.simulate_birth_death(birth_rate, death_rate, ...)` with rate objects                                                              |
  | `simulation.simulate_birth_death_process_from_contour_process(birth_rate, death_rate, terminal_time, ...)` | `simulation.simulate_contour_given_survival(birth_rate, death_rate, terminal_time=None, random_seed=None)`                                    |
  | `simulation.simulate_subcritical_survival_splitting(config)`                                               | `simulation.simulate_survival_splitting(config)`                                                                                              |
  | `inference.PiecewiseConstant`                                                                              | `inference.PiecewiseConstantModel`                                                                                                            |
  | `inference.PiecewiseLinear`                                                                                | `inference.PiecewiseLinearModel`                                                                                                              |

`simulate_birth_death_lifespans` keeps its name and signature.

#### Migrating

- `simulate_birth_death_process(b, d, times, ...)` with arrays: write `simulate_birth_death(PiecewiseConstant(b, times), PiecewiseConstant(d, times), ...)`, importing `PiecewiseConstant` from `bdsurv` (or pass `bdpinf.models.rate_functions.PiecewiseConstantRate`).
  With scalar rates write `simulate_birth_death(b, d, terminal_time, ...)`; the keywords `birth_rates`, `death_rates` and `times` are gone.
- `simulate_birth_death_linear(birth, death, ...)`: write `simulate_birth_death(birth, death, ...)`; rates may be `bdsurv.PiecewiseLinear` or `bdpinf` rate functions.
- `simulate_birth_death_process_from_contour_process(b, d, T, ...)`: write `simulate_contour_given_survival(b, d, T, ...)`; rate objects need no `terminal_time`.
- `simulate_subcritical_survival_splitting(config)`: write `simulate_survival_splitting(config)`.
  `bdsurv.SplittingConfig` is keyword-only, so `SplittingConfig(b, d, T, n)` must become `SplittingConfig(birth_rate=b, death_rate=d, terminal_time=T, n_particles=n)`.
- `inference.PiecewiseConstant` and `inference.PiecewiseLinear` (the `RateModel` families): rename to `PiecewiseConstantModel` and `PiecewiseLinearModel`.
  Code that means the `bdsurv` rate objects imports them from `bdsurv`.
- Code that read `bdsurv` internals (`bdsurv._extinction.pr_extinction`, `bdsurv.linear_rates`, `bdsurv.gillespie`) should follow the `bdsurv` 0.5.0 migration notes:
  for example `-math.expm1(bdsurv.log_survival_probability(b, d, T))` replaces `pr_extinction(b, d, T)`.

### Fixed

- `process`: `BirthDeathProcess.log_likelihood` now passes `initial_population` to the likelihood; with `condition_on_survival=False` and more than one founder it previously scored the process as if it had one.
- `visualization.scenario_row`, `rate_frame`: points where a rate is infinite (singular hazards at calendar time 0) are left out of the rate panels instead of breaking the axis limits.

## [0.4.2] --- 2026-11-13

- `visualization.figure_manifest`: `save_chart` records each figure it writes in `<output_dir>/.figure_manifest/<source>.txt`, naming the Quarto document or script that produced it; `prune_figures` (and `scripts/prune_figures.sh`) lists or deletes figures no live manifest mentions.

## [0.4.1] --- 2026-11-11

- `inference`: rate families take a minimum value (`PiecewiseConstant(min_value=...)`, `PiecewiseLinear(min_value=...)`, and `min_birth` / `min_death` on `BirthDeathModel.piecewise_constant` / `.piecewise_linear`).
  A log-transform `Param` with `lower = m` maps `natural = m + exp(u)`, so every fitted rate (`fit`, `fit_knots`, `fit_bayesian`, `sample_prior`) is at least `m`; `lower = 0` is unchanged.
  Fixed values below the minimum and equality groups mixing different minima raise `ValueError`, a rate within `exp(-12)` of its minimum counts as on the boundary, `profile_likelihood_interval` brackets down to the minimum, and `BayesianPriorConfig.exponential` rejects names with a positive minimum.

## [0.4.0] --- 2026-11-11

- `inference.FreeKnots(min_spacing=...)`: minimum distance between any two sorted knots (fixed knots included); `fit_knots` never evaluates or returns a closer placement in its Brent, differential-evolution and grid-Newton searches, the joint Newton steps or the final polish, and raises `ValueError` when the knots cannot fit at that spacing.
  The default `0.0` leaves the search unchanged.
- `inference.BayesianPriorConfig(exponential=...)`: name to mean of an Exponential prior on a natural-scale rate (the log-scale density carries the Jacobian), overriding the Normal settings for that name; used by `fit_bayesian`.
- `inference.sample_prior`: natural-scale draws from the prior `fit_bayesian` would use (Normal and Exponential priors, constraints applied).
- `simulation.sample_ages_in_ranges`: vectorised draws of ages inside `[lower, upper]` ranges from the non-spine age density, by inverse CDF on a grid, with a uniform fallback for ranges of zero mass.

## [0.3.2] --- 2026-11-11

- `simulation`: `bdsurv` pin moved to 0.4.0 (`c758873`, tag `v0.4.0`), which adds the conditioned contour simulators (`simulate_contour_given_population`, `simulate_contour_given_ages`) and the linear-rate contour process and splitting; the dependency floor is now `bdsurv>=0.4.0`.

## [0.3.1] --- 2026-11-03

- `inference.AgeData.from_year_ranges`: range-censored ages from calendar-year `[early, late]` date ranges, clipped to the birth support and measured back from the observation year.
- `analysis.subset_fitting`: `fit_subset`, `BayesianSubsetConfig` and `fit_subset_bayesian` take `early_column` and `late_column` and then fit over those date ranges (`age_column` still supplies the plotted ages and per-epoch counts).

## [0.3.0] --- 2026-11-03

**Breaking:** the simulators moved to `bdsurv` (pinned at `2c77b3a`), and `fit_knots(methods=...)` is replaced by `thorough`.

- `simulation`: the Gillespie, lifespan-at-birth, linear-rate and era-conditioning simulators now live in `bdsurv`, pinned by commit (`2c77b3a`).
  `simulate_birth_death_process`, `simulate_birth_death_lifespans` and `simulate_birth_death_linear` keep their names and signatures as thin adapters (`simulation.forward`) returning `BirthDeathProcess`; `simulate_birth_death_lifespans_arrays`, `LifespanSimulationArrays` and the era-conditioning functions are re-exported from `bdsurv`.
  The `simulation.linear_rates` and `simulation.survival_conditioning` modules are removed, and `death_time` in the records is now NaN (not `None`) for survivors.
- `simulation.conditioned`: splitting follows the adaptive `bdsurv` API (`SplittingConfig.replicates` and `max_restarts` replace `splitting_factor`; the result no longer has `survival_probability_estimate` or `level_survival_probabilities`).
- `tests/test_bdsurv_cross_checks.py`: the maths `bdsurv` duplicates (extinction and survival probabilities, level grid and replicates, death-time and event-time samplers, simulated extinction frequency) is checked against `bdpinf.models`.
- `visualization.plot_level_survival_probabilities`: removed, since `bdsurv` no longer reports per-level survival probabilities.
- `models.math_age_masses.cdf_log_masses`, `math_general.log_non_spine_cdf_kernel`, `log_spine_cdf_kernel`: range masses for non-piecewise-constant rates from the cumulative functions at the range endpoints, about 60 times cheaper than quadrature over every piece (1 ms against 61 ms per likelihood on 356 ranges), and equal to it to 1e-11.
- `inference.fit` gains `hessian_mode` (`"fwd-fwd"` exact and default, `"fwd-rev"`, or `"fd-grad"`, central differences of the gradient).
- `inference.AgeData.from_ranges`, `models.math_age_masses`: interval-censored ages, where each age is only known to lie in a range and the likelihood averages the age density uniformly over it (closed form for piecewise-constant rates, Gauss-Legendre otherwise); `fit` and `fit_bayesian` accept it.
- `inference.fit_knots` searches with `"brent"` for one free knot and `"grid-newton"` for several; `thorough=True` runs brent, de-profile and grid-newton in parallel processes (`workers`) and keeps the best (`KnotFitResult.method`, `method_results`).
  Knots named in `constraints.fixed` are left out of the search.
- `inference.fit` gains `thorough` (5 starts instead of 1).
- `inference.FreeKnots`, `inference.fit_knots`: fit the epoch boundaries (knot times) of piecewise-constant or piecewise-linear rates by maximum likelihood (profile search over the knots, then a joint polish) or with `fit_bayesian`, giving either just the number of knots or also their allowed ranges.
- `simulation.simulate_birth_death_linear`: exact event simulation for linear (or piecewise-linear) birth and death rates by inverting the cumulative hazard.
- `simulation.simulate_bdp_ages_given_size`: sample one spine and n-1 non-spine ages at a fixed population size.
- `analysis.asymptotic_consistency`: fixed-T growing-sample study (`run_fixed_time_replicate`, `fixed_time_size_grid`, `population_size_quantile`), generated by `scripts/generate_recovery_studies.py` and shown in validation notebook 09.
- `visualization.plot_parameter_consistency`: `x` and `log_x` options to plot against a column other than `T`.
- `visualization.plot_parameter_consistency`: y axes fit the data instead of starting at zero.
- Validation notebook 09: growth-rate consistency tab, single-age fit left out of the plots, and a table of the mean population size per scenario.
- Validation notebook 07: birth, death and growth rate consistency plots in tabs.

## [0.2.0] --- 2026-10-23

**Breaking:** the fitting API is replaced (see Removed); `bdsurv` pin moved to `e22adb8`.

### Added

- `inference.fit`, `FitResult`, `AgeData`, `BirthDeathModel`, `PiecewiseConstant`, `PiecewiseLinear`, `Constraints`: fit any rate-function family (piecewise constant, continuous or jump-form piecewise linear, room for sinusoids) by maximum likelihood, with a trust-region Newton optimiser on jitted JAX gradients and Hessians, constraints by parameter name, multi-start (including the birth/death mirror start), moment-estimator initial values, and `profile_likelihood_interval`.

- `models.math_general`: segment-wise Gauss-Legendre terms for $\mathcal W$ and the age densities for any `RateFunction` (`general_terms`, `terms_for`), sharing the `math_nested` function names; `math_age_densities` and the population likelihood (`calculate_populations_log_lik_from_terms`) now build on it.

- `inference.likelihood.log_likelihood_rates` and `calculate_unknown_spine_mixture_age_density_rates`: likelihood and mixture density for arbitrary rate functions.

- `inference.fit_bayesian` and `BayesianResult`: NUTS on the same parameterisation and constraints as the MLE.
  `BayesianResult.to_dict()` returns the dict layout used by `save_posterior_samples` and the application notebooks; `BayesianPriorConfig.resolve(model)` (and `resolve_tensors(n_epochs)` for piecewise-constant models) gives the prior locations and scales.

- `simulation.simulate_ages_from_rates`: exact age sampling for any rate functions.

- `scripts/bench_fitting.py`, `docs/design/FITTING_DERIVATIVES.md`: benchmarks of derivative variants, Mathematica-derived explicit scores, quadrature nodes and optimisers; `tests/test_explicit_scores.py` checks autodiff against the symbolic scores.

- `qmd_scripts/validation/time_varying_rates/03_piecewise_linear_recovery.qmd`: piecewise-linear fitting and recovery.

- `qmd_scripts/validation/survival_conditioned_simulation/` (`01_simulator_comparison`, `02_subcritical_splitting`): the `bdsurv` simulator-comparison notebooks, moved here so `bdsurv` no longer depends on `bdpinf`.

- `models.rate_functions` (`RateFunction`, `PiecewiseConstantRate`, `PiecewiseLinearRate`) and `models.math_age_densities`: spine, non-spine and random-individual age densities/CDFs for time-varying (piecewise-linear) birth and death rates, with a notebook of density shapes (`qmd_scripts/validation/time_varying_rates/`).

- `visualization.age_density_plots` (`scenario_panel`, `scenario_row`, ...) and a non-spine age-shapes notebook (`02_non_spine_age_shapes.qmd`).

- `models.math_nested`: exact epoch-wise nested integral $\mathcal W(b)=1/\pi(b)$, $I(T)$ and the age densities in the paper's notation, all in log space; `inference.likelihood.resolve_spine_ages` shared by `log_likelihood`, `fit_birth_death_processes` and the Bayesian model.

### Removed

- `inference.fit_birth_death_processes`, `fit_from_data_frame`, `ParameterConstraints`, `ConvergenceConfig`, `fit_birth_death_processes_bayesian`, `BayesianModelConfig`, `mle_init_log_rates` and the Adam/SGD optimiser runners: use `fit`, `AgeData.from_data_frame`, `Constraints`, `fit_bayesian` and `init=`.
  `analysis.get_selected_attempt` is gone; `FitResult` carries `nll_history`, `method` and `n_iter`.

### Fixed

- `models.math_ages`: multi-epoch spine-age atom at `age == T` (the previous value included a spurious factor $1-q(T)$, so density plus atom summed to less than 1; one-epoch results were unaffected), and the non-spine density at `age == T`, which now continues the interior density.
  Fitted rates can change slightly for multi-epoch data that contain a surviving founder.
- Spine ages within `isclose` tolerance of `T` are snapped to exactly `T` so they receive the atom (previously the interior density).
- `models.math_populations`: the population term is no longer evaluated through `1 - pi(T)`, which lost up to \~4e-4 in the log-likelihood when $\pi(T)\sim10^{-13}$ and returned `-inf` where $\pi(T)$ underflows (e.g. $\lambda=2\mu$, $T=100$ now gives the correct finite value); the multi-start ($Z_0>1$) probability of $Z_T=0$ is now $P_0(T)^{n_0}$.
- `BirthDeathProcess.log_likelihood` uses the labelled spine (when exactly one) instead of re-detecting it.

### Changed

- Fitting is about 5 times faster on the regression set (95 s to 17 s for 15 fits; milliseconds once compiled): the jitted objective is cached per model and constraint structure and the age vector is padded to power-of-two buckets.
  `analysis.FitModelConfig`/`fit_single_model` now return a `FitResult`; recovery-study helpers and `fit_subset` use `fit`.
  `models.math_populations` gained terms-based `*_from_terms` functions (the array functions are unchanged).

- `models.math_ages` removed: use `models.math_nested` (`nested_terms(birth, death, times)` then `non_spine_log_density` / `spine_log_density`, `.sum()` for a log-likelihood).
  `nested_terms` and the density functions now validate concrete (non-traced) inputs.

- `models.math_nested`: $N(T)$ is now the extinction odds $I(T)=P_0/(1-P_0)$; `log_extinction_numerator` renamed `log_extinction_odds`, `NestedTerms.log_n_*` renamed `log_i_*`, and new `log_extinction_and_survival_pr` returns $\ln P_0$ and $\ln(1-P_0)$ (shared by `math_extinction` and `math_populations`).

- `models.math_extinction`: only `calculate_extinction_pr` remains (dropped `pr_extinction_numerator`, `log_pr_extinction_numerator`, the unused `_integrand_surv_from_weighted_birth_time` and the `_skip_normalization` kwarg).

- `models.math_age_densities`: `log_nested_w` and `age_log_densities` renamed `log_nested_w_general` and `age_log_densities_general` to stop clashing with `math_nested`.

- `analysis.bootstrap_date_density.load_bootstrap_samples` no longer reads the old `doc_id_samples` key (schema < 2); regenerate old `bootstrap_samples/*.npz` files.

- `unbias` renamed `condition_on_survival` everywhere; `log_likelihood()` now defaults to `True`, matching `BirthDeathProcess.log_likelihood()` and `fit_birth_death_processes()` (it was `False` in the free function).
  `calculate_populations_log_lik` keeps its unconditional default.

- `negative_log_likelihood` (free function and `BirthDeathProcess` method) removed; negate `log_likelihood`.

- `analysis.fit_single_model` (via `FitModelConfig`, which gains `optimizers`, `optimizer_kwargs`, `convergence_config`, `param_constraints`) replaces `fit_single_epoch_replicate`; failed fits are logged at warning level instead of silently dropped.

- `simulation` no longer re-exports `SplittingConfig`/`select_level_times_for_band` (import from `bdsurv`); it now exports `ConditionedTrajectory`, and `inference` exports `ParameterConstraints`.

- Removed unused API: `utils.ensure_directory`, `analysis.{compute_parameter_summary, extract_rate_arrays, summarize_fit_success, extract_epoch_parameter_arrays, first_failed_fits}`, `visualization.parameter_plots` and `inference.fit_birth_death_processes_bayesian_from_data_frame`.

- Docs: `CONTRIBUTING.md` is now the single command reference and `CLAUDE.md` drops its stale architecture notes (data pipeline, CLI, `core_analysis`) in favour of a layer map; `docs/parameter_constraints.md` is folded into the `ParameterConstraints` docstring; Google-style docstrings converted to NumPy style; paper citations use `[paper: Theorem ?]` placeholders instead of manuscript file paths.

- Docstring math now uses `$...$` / `$$...$$` (inside raw docstrings) instead of Sphinx `:math:` roles: with `parser: numpy` great-docs left the roles as literal text, so no formula rendered in the API reference.

- `calculate_unknown_spine_mixture_age_density` and the age samplers evaluate densities in one vectorised pass instead of one call per age.

- Population and age likelihoods are computed from the paper's $\mathcal W$ (restart principle) in one $O(K+n\log K)$ pass; the time-reversal machinery was removed (`_reverse_time`, `calculate_log_lik_lifetimes`, `calculate_log_pr_extinction_given_initial_lifetimes`, `calculate_log_lik_initial_lifetimes_given_(non_)extinction`).
  Public likelihood signatures are unchanged.
  The NumPyro model now calls the shared likelihood core.

- **Breaking:** split out of the `inf-bp-texts` monorepo into this
  standalone, domain-free `bdpinf` package (import name `bdpinf`).
  The NT
  manuscript application (data download/cleaning, `constants`/`schemas`,
  CLI) now lives in a separate `nt-manuscripts` repository that depends on
       `bdpinf`.
       Renamed alongside the split, with no deprecation aliases:
       `BirthDeathProcess` moved from `models.birth_death_process` to the
       top-level `process` module; `from_manuscript_records` → `from_records`;
       `manuscript_records`/`manuscript_ages`/`manuscript_id` →
       `records`/`ages`/`individual_id` (and the matching `n_manuscripts` →
       `n_individuals`, `surviving_manuscripts` → `surviving_records`,
       `extinct_manuscripts` → `extinct_records`); `ManuscriptSubset` → `DataSubset`;
       `fit_manuscript_subset[s][_bayesian]` → `fit_subset[s][_bayesian]`;
       `manuscript_date_density` → `date_range_density`.
       `BirthDeathProcess.plot_genealogy_tree()` was removed; use the free
       function `bdpinf.visualization.genealogy.plot_genealogy_tree(process)`
       instead (dependency inversion: `visualization` now depends on `models`,
       not the reverse).
       `get_project_root` → `find_project_root` (now takes configurable
       `markers`/`env_var`), moved from `_paths.py` to `paths.py`.
       `save_chart`/`save_chart_html` no longer assume a Quarto project: when
       `output_dir` is omitted, resolution now goes module default
       (`set_figure_dir`/`get_figure_dir`) → `$BDPINF_FIGURE_DIR` env var →
       `Path.cwd() / "figures"`.

- Added `itables` as a dependency: two validation notebooks use it for
  sortable/paginated interactive tables (missed in the initial split's
  dependency list).

- **Breaking:** `simulate_birth_death_process_from_contour_process` and
  `simulate_subcritical_survival_splitting` (plus `SplittingConfig`,
  `select_level_times_for_band`) moved out of `simulation.simulator` /
  `simulation.splitting` into the new standalone
  [`bdsurv`](https://github.com/jaycrick/bdsurv) package, extracted so the
  underlying simulation methodology can be published independently of this
  package's inference stack.
  `bdpinf.simulation` (`simulation.conditioned`)
  now re-exports thin adapters with the same names and signatures that wrap
  `bdsurv`'s results back into `BirthDeathProcess`, so no caller-visible
  behaviour changed; only the module `simulation.splitting` was removed
  (`simulation.simulator` keeps every other simulator).
  `bdpinf` now depends
  on `bdsurv`.

## [0.1.0] --- pre-split (monorepo inf-bp-texts)

### Added

- `scripts/resume_render_all.sh`: resumes the `render_all.sh` job chain when
  `generate_recovery_studies.slurm` has already completed, and resumes
  `generate_bootstrap_kde_samples.slurm` at the specific subgroups it did not
  reach before a prior run timed out.
- `qmd_scripts/core_analysis/03_multi_epoch/manuscript_survival_proportion.qmd`:
  LaTeX (booktabs/siunitx) tables for the HT proportion-alive, ever-created, and
  per-era estimates; an "ever existed" (total ever created) summary chart across
  all subsets with 95% CrI; and a joint, horizontally jittered per-era proportion
  chart comparing the four scripture-section corpora on shared axes.
- `qmd_scripts/core_analysis/03_multi_epoch/manuscript_survival_proportion.qmd`:
  a fourth "Per-era ever created" LaTeX table tab (with an "Extant" column
  showing the observed surviving count alongside the HT median/CrI), and a new
  "Sensitivity --- Excluding Ante Nicaea Manuscripts" section that reproduces every
  result, figure, and table using only survivors dated after 325 CE (same
  posterior samples, no MCMC refit); ex-variant figures are saved with an
  `_ex_ante_nicaea` filename suffix alongside the originals.
- `qmd_scripts/core_analysis/03_multi_epoch/manuscript_survival_proportion.qmd`:
  "Total Ever Created by Subset" per-era charts (`03f_era_ever_<key>.pdf`,
  log-scale median + 95% CrI whiskers), matching the existing per-era
  proportion-alive split charts, in both the main and excluding-Ante-Nicaea
  sections.
- `src/bdpinf/analysis/latex_tables.py`: `crosstab_latex_table()`, a
  generic booktabs/siunitx renderer for `pd.crosstab` results.
  `qmd_scripts/core_analysis/01_data_exploration/manuscript_data_exploration.qmd`
  uses it to add three cross-tabulation summary tables (manuscript Type ×
  Epoch, Type × Section, and Epoch × Section) with matching LaTeX output.

### Changed

- `qmd_scripts/core_analysis/03_multi_epoch/manuscript_survival_proportion.qmd`:
  the four per-subject chart loops ("Per-Era Breakdown by Subset" and "Total
  Ever Created by Subset", in both the main and excluding-Ante-Nicaea sections)
  now render as a `panel-tabset` (one tab per subset) instead of six stacked
  charts under a single heading, aligning with the tab conventions already used
  in `ntvmr_birth_death_bayesian.qmd`.
  Saved figure files are unchanged.
- `qmd_scripts/core_analysis/03_multi_epoch/manuscript_survival_proportion.qmd`:
  the per-era proportion-alive chart is now saved as one image per subset
  (`03f_era_<key>.pdf`) instead of a single faceted `03f_all_subsets_era.pdf`;
  the joint scripture-section per-era chart (`03f_joint_era_sections.pdf`) no
  longer connects medians with a line and dodges the four corpora closer
  together within each era.
- `analysis.subset_inference.build_manuscript_subsets` and the core-analysis
  notebooks: the groups-1--3 subset's display label changed from
  "Non-Lectionary" to "Continuous Text" across all charts, table headers, and
  notebook prose (the internal `non_lectionary` key and figure filenames are
  unchanged).
- `constants.BIRTH_LOG_PRIOR_LOC`: updated from -2.0 to -3.0, the material-
  informed Bayesian prior mean applied uniformly to all free birth-rate
  parameters.
- `constants.DEATH_LOG_PRIOR_LOC_SIX_ERA`: Post Islamic Conquest log death-rate
  prior mean aligned to Late Byzantium (-4.25 -> -5.6), reflecting a shared
  durable (animal skin) writing-material assumption for both eras.

### Fixed

- `bdpinf.visualization.bayesian_plots`: ridgeline (joyplot) ridges in
  `posterior_rates_chart`/`prior_rates_chart`/`prior_posterior_rates_chart`
  now reflect posterior spread.
  Previously each ridge was independently
  peak-normalized (every ridge forced to peak at 1.0), which erased variance
  differences across categories/panels.
  `_histogram_ridge_rows` now
  area-normalizes each ridge, and a new `_rescale_bins_to_global_peak` pass
  rescales all ridges sharing a y-scale by the single tallest peak in the
  figure, so tightly concentrated posteriors render taller than diffuse
  ones while remaining insensitive to raw draw count.

- `scripts/generate_bootstrap_kde_samples.slurm`: raised `--time` from 2h to
  5h (the job was timing out partway through the 7-subgroup sweep at \~2000s/
  subgroup) and right-sized `--cpus-per-task`/`--mem-per-cpu` down to match
  observed utilization (single-threaded, \~5.5 GB peak).

- `scripts/generate_recovery_studies.slurm`, `scripts/render_cpu_light.slurm`,
  `scripts/render_cpu_parallel.slurm`: right-sized `--cpus-per-task`,
  `--mem-per-cpu`, and `--time` to match observed CPU/memory utilization from
  completed runs, freeing up shared cluster resources.

- `bdpinf.data.data_cleaning.run_cleaning_pipeline`: single canonical
  entry point for producing `manuscript_analysis_cleaned.csv`, now the only
  code path `bdpinf ntvmr clean` uses.
  Composes a docID-based group
  filter, explicit removal of "merged" manuscripts (both `earlyYear` and
  `lateYear` are 0 --- see `identify_merged_manuscripts`, confirmed examples
  P14/P58/P67/074/081), the existing XML-based date cleaning, manual
  corrections loaded from the new version-controlled
  `data/manual_corrections.yaml` (via `load_manual_corrections`, replacing
  the two previously duplicated hardcoded correction dicts), and
  `fill_orphaned_book_sections` (sets a manuscript's section flag when a book
  from that section is present but the section itself is unmarked), and
  `clear_lectionary_sections` (lectionaries, `group == 4`, never carry
  `section_e`/`a`/`p`/`r` --- only `section_K`/`section_l` apply to them;
  this corrects both raw content-overview mis-parses and any orphaned-book
  fill that would otherwise apply to a lectionary's excerpted reading).
  `manuscript_data_exploration.qmd` no longer computes or writes the cleaned
  CSV; it is now a read-only review surface over the CLI's output.

- `qmd_scripts/core_analysis/04_bayesian/ntvmr_birth_death_bayesian.qmd`:
  new "All-Subsets Rate Comparison (Bayesian Medians)" section --- a
  multi-series `mark_line(point=True)` chart (one line per subset, epoch on
  the x-axis) following the posterior median at each epoch, mirroring the
  non-Bayesian point-estimate comparison in the multi-epoch MLE notebook;
  saved as `04a_subset_comparison_{birth,death,halflife}_median`.

- `qmd_scripts/core_analysis/04_bayesian/ntvmr_birth_death_bayesian.qmd`:
  "Rates by Epoch" birth-rate panels now also save a variant excluding the
  Modern Era epoch (`04a_rates_<subset>_birth_no_modern`), so the
  earlier-epoch spread isn't compressed by the widest posterior.
  "Rates by Tradition (per epoch)" birth/death/half-life panels likewise
  gain a genre-only variant excluding the Non-Lectionary and Lectionary
  whole-corpus splits (`04a_trad_<epoch>_{birth,death,halflife}_no_corpus`),
  so Gospels/Acts/Pauline/Revelation aren't dwarfed by the larger corpora.
  The "All-Subsets Rate Comparison (Bayesian Medians)" birth/death/half-life
  line charts gain the same genre-only variant
  (`04a_subset_comparison_{birth,death,halflife}_median_no_corpus`), and all
  six panels (full-subset and genre-only) now always show a legend, split
  into two columns via `alt.Legend(columns=2)` so entries wrap onto multiple
  rows instead of one long row.

- `inference.persistence.save_recovery_results`/`load_recovery_results`:
  schema-agnostic `.npz` round-trip for tidy per-replicate recovery-study
  tables, alongside the existing posterior-sample persistence.
  New
  `analysis.single_epoch_recovery` and `analysis.multi_epoch_recovery`
  modules factor the simulate-then-fit replicate logic out of the five
  heaviest `qmd_scripts/validation` notebooks, and
  `scripts/generate_recovery_studies.py` (+ `scripts/generate_recovery_studies.slurm`)
  precomputes them once instead of on every render --- see
  `docs/design/RECOVERY_STUDY_DATA_PIPELINE.md`.

- `visualization.altair_theme.save_chart` gains a `keep_title` keyword
  (default `False`): saved PDFs now have their title stripped by default via
  the new `_untitled()` helper, since figures are captioned separately in
  notebook prose; pass `keep_title=True` to preserve the baked-in title.
  Handles single, layered, concat, and facet charts.

- `visualization.bayesian_plots.posterior_rates_chart` gains a
  `distribution_label` keyword (default `"Posterior distribution"`) and now
  attaches a top-oriented legend ("Posterior distribution" / "95% CrI") to
  the ridge area and CI-bar layers; `prior_rates_chart` overrides it to
  `"Prior distribution"`.
  Per-row facet height is now computed from the
  category count so the exported figure lands near the project's usual
  `300x200`, instead of ignoring `save_chart`'s `height=` (which facets can't
  honour directly).

### Fixed

- `visualization.bayesian_plots._panel_rows`/`_ridgeline_layers` and
  `_prior_posterior_rows`/`_prior_posterior_layers` --- ridge areas are now
  binned and peak-normalized in numpy (`_histogram_ridge_rows`) instead of
  via Vega-Lite's in-spec `transform_bin`/`transform_aggregate`/
  `transform_impute` pipeline, so every ridge peaks at `1.0` regardless of
  draw count or spread; the shared facet y-scale domain is fixed to
  `[0, 1]`.
  Fixes prior/posterior and cross-epoch/cross-subset ridge plots
  rendering with wildly mismatched or flattened areas.

- `visualization.bayesian_plots._ridgeline_layers` --- the "95% CrI" legend
  entry rendered as a filled square (indistinguishable from the
  distribution legend) because it shared the `opacity` channel with the
  ridge area, and Vega-Lite merges same-channel legends across layers,
  keeping only one symbol.
  The median point and CI bar now use their own
  `shape`/`color` channels respectively, so the distribution, median (filled
  circle), and 95% CrI (black line) legends render as three distinct
  entries.
  Affects all `04a_rates_*`/`04a_halflife_*`/`04a_trad_*` figures
  built via `posterior_rates_chart`.

- `qmd_scripts/validation/single_epoch/06_bulk_inference.qmd` --- the joint
  λ/μ rate heatmap (`vse06_rate_heatmap_*`) dropped its custom
  `_anchored_bin()` helper in favour of Altair's `alt.Bin(maxbins=25)`,
  `_heatmap_subset()` now returns arrays instead of a dict, and the x-axis
  domain starts at the filtered minimum instead of 0 (y stays anchored at
  0).
  The death/birth-rate non-boundary histograms
  (`vse06_{birth,death}_rate_histogram_non_boundary`) now show gridlines
  only at round-number major ticks (`_major_gridline_values`) instead of one
  per histogram bin.

- `t₁/₂ (years)` / `t₁₂ (years)` half-life axis titles and panel labels
  (multi-epoch MLE and Bayesian notebooks) replaced with the single Unicode
  character `t½` for consistent, correctly-kerned rendering.

- `visualization.bayesian_plots._ridgeline_layers`/`_prior_posterior_layers`
  --- the median-point and CI-bar x-encodings left `title` unset, so
  layering them with the ridge area (whose x carries the real axis title)
  made Vega-Lite comma-join the three layers' distinct field names into an
  axis title like `"Rate per year, rate, ci_low"`; both now repeat the
  area's title.

- `visualization.age_fit_plot.creation_year_fit_chart` --- replaced the
  scaled continuous density-curve overlay with a true expected-count
  histogram sharing the observed histogram's bin edges (density evaluated at
  each bin midpoint × bin width × sample size), so the figure reads as a
  layered histogram ("Observed" vs "Expected") instead of a bar+line mix;
  the shared x-domain now extends to cover the fitted distribution's range
  even where it reaches past the observed data.
  Used by all `02a_age_fit_*`,
  `02b_*_ages`, and the multi-epoch birth-time saver.

- `visualization.age_fit_plot.creation_year_fit_chart` --- both histogram
  layers were missing `bin="binned"` on their `x` encoding, so Vega-Lite
  rendered each bin as a small floating rectangle instead of a true bar
  reaching the zero baseline; opacity dropped to `0.3` with `binSpacing=0`
  to match the project's other overlaid-histogram figures.
  Affects the
  same `02a_age_fit_*`/`02b_*_ages`/birth-time figures as above.

- `visualization.plotting.rate_ci_panel` --- the rate axis now always shows
  gridlines, and log-scale panels (death rates, half-lives) restrict ticks
  to clean powers of ten instead of Vega-Lite's default log ticks, which
  could overlap or omit decades entirely across several orders of magnitude.

- `visualization.correlation_plots.posterior_rate_correlation` and
  `correlation_heatmap_chart`: births-then-deaths correlation matrix of
  per-epoch posterior draws, rendered as a diverging heatmap (colourblind-
  friendly RdBu palette, `DIVERGING_RDBU` in `altair_theme`, centred at zero)
  with the correlation value overlaid on each cell.
  Wired into all four
  `04_bayesian` notebooks; the pre-existing `01a_section_correlation_heatmap`
  in `manuscript_data_exploration.qmd` now goes through the same builder for a
  consistent house style instead of an inline Vega `redblue` scheme.

- `visualization.bayesian_plots.prior_posterior_rates_chart` and
  `PriorPosteriorRatePanel`: ridgeline overlay of prior (dashed outline) vs.
  posterior (filled), one row per category --- unlike `posterior_rates_chart`,
  prior and posterior share one row-facet cell (no column facet) so they can
  be compared directly at a glance.
  Added to `ntvmr_birth_death_bayesian.qmd`
  under both existing posterior tabsets ("Rates by Epoch (per tradition)" and
  "Rates by Tradition (per epoch)"), split into birth/death/half-life; each
  row uses that subset's own actual fitted prior (six-era vs.
  lectionary-durable), looked up from `bayesian_configs`.

- `visualization.bayesian_plots.prior_rates_chart` and
  `prior_rate_samples`: ridgeline (joyplot) of per-epoch prior rate
  distributions, in the same style as `posterior_rates_chart`.
  Renders
  deterministic quantile samples (Hazen plotting positions) of the log-normal
  birth/death priors rather than random draws; `prior_rate_samples` exposes
  the raw birth/death sample arrays so callers can split birth, death, and
  half-life into separate figures.
  Wired into all four `04_bayesian`
  notebooks (`ntvmr_birth_death_bayesian`, `ntvmr_single_epoch_bayesian`,
  `kashouh_single_epoch_bayesian`, `kashouh_family_k_bayesian_inference`).
  In `ntvmr_birth_death_bayesian.qmd`, both the prior-rate ridgelines and the
  existing posterior rate ridgelines (by tradition and by epoch) are now
  split into separate birth/death/half-life figures, matching the layout of
  `ntvmr_birth_death_inference.qmd`'s MLE rate plots.

- `manuscript_survival_proportion.qmd` rewritten to use a
  **Horvitz-Thompson (HT) inverse-probability-weighting estimator** in place of
  the multilevel-splitting conditioned sampler.
  For each surviving manuscript
  $i$ born at year $y_i$, the survival probability
  $P_i = \exp(-\int_{y_i}^T \mu\,\mathrm{d}t)$ is computed analytically from
  the posterior death-rate schedule; total manuscripts ever created is estimated
  as $\hat N = \sum 1/P_i$ and the proportion alive as $n / \hat N$.
  Posterior
  uncertainty is propagated over all 4,000 NUTS draws; date uncertainty is
  propagated over 2,000 bootstrap-resampled creation years.
  Also fixes a data
  loading bug: the subset filter now uses `group.isin([1,2,3])` (matching
  `build_manuscript_subsets`) rather than `section_l != 1`.

- `analysis.bootstrap_date_density.bootstrap_epoch_counts` /
  `bootstrap_target_ranges`: bucket bootstrap resampled years into epochs and
  return the 2.5th--97.5th percentile count interval as `[lo, hi]` windows
  (last era always unconditioned); used by `docs/date_uncertainty.qmd`.

- `analysis.bootstrap_date_density`: new module for bootstrap KDE-quantile
  date resampling.
  Adds `bootstrap_quantile_resample_dates` (vectorized
  reimplementation of the weighted boundary-corrected KDE + Hazen-quantile
  pipeline from `quantile_resample_dates`, batched over 100,000 bootstrap
  draws without calling scipy in a loop), `save_bootstrap_samples` /
  `load_bootstrap_samples` (compressed `.npz` persistence of the
  `[n_bootstrap, n]` `doc_id_samples` / `resampled_years` arrays), and the
  internal `_build_weight_matrix` / `_resample_batch` helpers.
  The identity
  multiplicity exactly reproduces `quantile_resample_dates`.

- `scripts/generate_bootstrap_kde_samples.py`: Typer CLI that runs
  `bootstrap_quantile_resample_dates` over the seven standard manuscript
  subgroups (full, non_lectionary, lectionary, section_e/a/p/r) and writes
  the results to `bootstrap_samples/<subgroup>.npz` at the project root.

- `docs/date_uncertainty.qmd`: new documentation page covering the full
  manuscript date uncertainty pipeline --- year explosion, boundary-corrected
  weighted KDE, Hazen-quantile inversion, and the bootstrap vectorized
  reimplementation with mathematical derivations; added to the Docs navbar
  in `_quarto.yml`.

- README: new "Manuscript date uncertainty" section explaining the
  deterministic KDE-quantile pipeline and bootstrap extension, with code
  snippets for generation and loading.

- `.gitignore`: `bootstrap_samples/` (large generated artifacts, regenerate
  via the CLI script).

- `simulation.survival_conditioning`: new module for conditioned survival
  estimation via multilevel splitting.
  Adds `_simulate_era_core` (JIT-compiled
  single-era event loop resumable from an arbitrary alive-population state),
  `sample_conditioned_survival_process` (filter + clone + advance per era to
  produce matched trajectories), `sample_conditioned_survival_per_posterior`
  (one matched trajectory per Bayesian posterior draw, returns a tidy DataFrame),
  `build_target_ranges` (observed survivor counts → inclusive per-era bounds with
  optional tolerance), and result dataclasses `MatchedSurvivalSample` /
  `ConditionedSurvivalResult` / `EraConditioningDiagnostic`.

- `inference.persistence`: `save_posterior_samples` / `load_posterior_samples`
  --- thin `.npz` wrappers for persisting Bayesian posterior rate samples to disk
  so downstream notebooks can skip MCMC re-runs.

- `qmd_scripts/core_analysis/04_bayesian/ntvmr_birth_death_bayesian.qmd`: added
  a "Save Posterior Samples" cell that writes each subset's posterior draws to
  `posterior_samples/{subset}.npz` after the MCMC completes.

- `qmd_scripts/core_analysis/03_multi_epoch/manuscript_survival_proportion.qmd`:
  new notebook estimating the proportion of NT manuscripts currently alive vs
  ever created, with per-era breakdown and posterior uncertainty; loads
  `posterior_samples/{subset}.npz` and runs the conditioned sampler.

- `simulation.simulate_birth_death_lifespans`: new JAX/JIT-compiled birth-death
  simulator using the lifespan-at-birth algorithm.
  Each individual's death time is
  pre-sampled at birth from a piecewise-exponential distribution; the event loop runs
  inside `jax.lax.while_loop`.
  API mirrors `simulate_birth_death_process`; the
  returned `BirthDeathProcess.manuscript_records` includes a `birth_epoch` column.

- `simulation.simulate_birth_death_lifespans_arrays`: raw-array entry point (no
  DataFrame overhead) that exposes per-individual `birth_times`, `death_times`,
  `birth_epochs`, and `survived` flags --- the hook needed by a future multilevel-splitting
  estimator to count epoch-specific survivors.

- `simulation.LifespanSimulationArrays`: `NamedTuple` returned by the above.

- `qmd_scripts/validation/single_epoch/01_simulation_checks.qmd` and
  `qmd_scripts/validation/multi_epoch/01_simulation_checks.qmd`: lifespan-at-birth
  simulator added as a third comparator alongside direct sampling and the Gillespie
  full-process; includes population histogram, spine/non-spine KDE panels, and
  Anderson-Darling/KS goodness-of-fit tests against both existing methods.

### Changed

- `qmd_scripts/core_analysis/03_multi_epoch/ntvmr_birth_death_inference.qmd`:
  death-rate axis title corrected from `μ (loss probability/year)` to `μ` (a
  birth-death rate is not bounded by 1 and is not a probability per year).

- `visualization.bayesian_plots.posterior_rates_chart`: gains a `log_scale` keyword
  argument; when `True`, draws are binned in log10 space and both the area ridge
  and the median/CI overlays are rendered on a log-scale x-axis.
  All existing call
  sites default to `log_scale=False` so behaviour is unchanged.

- `visualization.altair_theme.save_chart` / `save_chart_html`: `output_dir` now
  defaults to `get_project_root() / "figures"` (was cwd-relative `"figures"`), so
  figures no longer scatter into per-notebook subdirectories when run via
  `quarto preview` or individually.

- All `qmd_scripts/` notebooks: `figures_dir` now resolves to a mirrored subpath
  under the repo-root `figures/` tree (e.g. `figures/core_analysis/04_bayesian/`),
  and all `save_chart` / `save_chart_html` / `save_multi_epoch_*` calls thread
  `output_dir=figures_dir`.
  Figure stems are shortened to a `<prefix>_<descriptive>`
  pattern (e.g. `04b_prior_posterior.pdf`) with the prefix encoding the source
  notebook; this resolves filename collisions that existed across sibling notebooks.

- `visualization.bayesian_plots.posterior_rates_chart` now renders overlapping
  ridgeline (joyplot) plots with correct per-cell height (`step = 20` px) and
  in-spec Vega-Lite binned density (`transform_bin` → `transform_aggregate` →
  `transform_impute`) replacing the Python-side boundary-corrected KDE; the
  posterior median is shown as a `mark_point` and the equal-tailed 95% credible
  interval as a ticked `mark_errorbar` along each row's baseline; `RatePanel`
  carries raw posterior `samples` (shape `n_draws × n_categories`) instead of
  pre-computed summary arrays.
  All four `04_bayesian/` notebooks updated.

- `visualization.bayesian_plots.trace_chart` now returns `list[alt.Chart]`
  (one independent chart per `TracePanel`) instead of a single `alt.ConcatChart`
  grid; the y-axis no longer anchors at zero (`scale=alt.Scale(zero=False)`)
  so trace variation fills the panel.
  All four `04_bayesian/` notebooks updated
  to loop over the list and arrange panels via Quarto `# | layout-ncol: 2`
  (simple cells) or `::: {layout-ncol=2}` fenced divs (panel-tabset loops).

### Added

- `analysis.latex_tables`: new module providing a generic booktabs + siunitx
  LaTeX table renderer (`rates_latex_table`) and four assembly helpers
  (`subset_fits_latex_by_epoch`, `subset_fits_latex_by_subset`,
  `bayesian_results_latex_by_epoch`, `bayesian_results_latex_by_subset`) that
  emit `\multirow` parameter groups, `S[table-format=…]` numeric columns,
  and `\num{}`-bracketed CI/CrI columns.
  All names re-exported from
  `bdpinf.analysis`.

- `analysis.latex_tables`: four new half-life table helpers
  (`subset_fits_halflife_latex_by_epoch`, `subset_fits_halflife_latex_by_subset`,
  `bayesian_results_halflife_latex_by_epoch`, `bayesian_results_halflife_latex_by_subset`)
  that append a second $t_{1/2} = \ln 2 / \mu$ table (in whole years) alongside
  each rates table.
  MLE uncertainty uses the delta method and CI inversion;
  Bayesian uncertainty is derived directly from the death-rate posterior samples.
  Both multi-epoch notebooks (`03_multi_epoch`, `04_bayesian`) updated to emit
  the half-life table within each LaTeX tab.

- Half-life companion figures added to both multi-epoch notebooks alongside every
  death-rate figure: MLE notebook uses `rate_ci_panel` (dot-and-whisker, log scale)
  for the per-tradition and per-epoch tabsets plus a line chart for the cross-subset
  comparison; Bayesian notebook uses a `posterior_rates_chart` ridgeline (log scale)
  for both tabsets.
  Half-lives are `ln 2 / μ` with CI derived from inverting the
  death-rate CI (MLE) or transforming posterior samples directly (Bayesian).

- `analysis.subset_inference`: `BayesianSubsetConfig` frozen dataclass plus two
  new functions --- `fit_manuscript_subset_bayesian` (picklable per-worker
  function running MLE→NUTS for one subset) and `fit_manuscript_subsets_bayesian`
  (parallel driver using `joblib.Parallel(n_jobs=-1)`, mirroring the existing
  validation-notebook convention).

- `qmd_scripts/core_analysis/03_multi_epoch/ntvmr_birth_death_inference.qmd`:
  added two Quarto tabset panels comparing rates --- "Rates by Epoch (per
  Tradition)" and "Rates by Tradition (per Epoch)" --- plus a "LaTeX Tables"
  section with copiable booktabs/siunitx code blocks in both slicings.

- `qmd_scripts/core_analysis/04_bayesian/ntvmr_birth_death_bayesian.qmd`:
  expanded to run all six subsets in parallel (`TRIAL_SUBSET = None`); added
  tabset panels for posterior rates by tradition (per epoch) and by epoch (per
  tradition); added trace-plot tabset (one tab per tradition); added per-subset
  LaTeX table section with mean/median/95 % CrI columns; aligned lectionary
  subset to 380 CE epoch start (matching the MLE notebook); fixed prose to
  reflect actual config (`target_accept=0.8`, `max_tree_depth=8`, NumPyro).

- `qmd_scripts/validation/single_epoch/06_bulk_inference.qmd`: reordered figure
  flow (histograms → heatmaps → scatter); histograms and scatter plots now have
  interactive legend toggles for boundary/non-boundary groups; two new λ-vs-μ
  count heatmaps added (all fits and non-boundary only) with the true parameter
  value marked by a cross; scatter plots now IQR-filtered before display so the
  interactive Vega-Lite spec stays small; "Mean Fitted Rates vs Population Size"
  section header corrected to "Fitted Rates vs Mean Population Age".

- `data.ntvmr.download_all_manuscripts` now runs a fast connectivity preflight
  via `check_ntvmr_reachable()` before starting the download loop; if the server
  is unreachable it returns immediately with `stats["preflight_failed"] = 1` instead
  of grinding out 200 silent connection failures.
  Error stats now include
  `connection_errors` (network/exception) and `error_responses` (server returned
  `<error>` XML) sub-counts alongside the existing `errors` total.
  `NTVMR_GET_URL`
  constant replaces the two duplicated inline f-strings.

- `cli ntvmr download-all` gains `--verbose`/`-v` and `--log-file PATH` options;
  `--log-file` attaches a `FileHandler` to the `bdpinf` package logger so all
  progress and error detail is persisted to a file.
  The summary line now shows the
  error sub-counts, and a human-readable "server appears unreachable" hint is printed
  when `preflight_failed` is set.

- `visualization.era_shading` --- `era_band_chart` and `year_to_century_coord`:
  reusable helpers that build alternating era background-band and label layers
  from any `EpochDefinition` tuple (e.g. `MANUSCRIPT_EPOCHS_SIX_ERA`) for
  figures using a quantitative century axis; re-exported from
  `bdpinf.visualization`.

- `visualization.altair_theme.save_chart_html` --- exports an Altair chart to a
  self-contained interactive HTML (Vega + vega-embed inlined); re-exported from
  `bdpinf.visualization`.

- `figures/mde_temporal_distribution_eras.pdf` --- era-shaded variant of the
  temporal distribution figure with alternating bands and era labels from
  `MANUSCRIPT_EPOCHS_SIX_ERA`; generated by `manuscript_data_exploration.qmd`.

- `figures/mde_temporal_distribution.html` --- interactive HTML export of the
  temporal distribution figure (legend-filter, brush, tooltips preserved);
  generated by `manuscript_data_exploration.qmd`.

- `constants.DEATH_LOG_PRIOR_LOC_SIX_ERA`, `DEATH_LOG_PRIOR_LOC_DURABLE`,
  `BIRTH_LOG_PRIOR_LOC`, `LOG_RATE_PRIOR_SCALE` --- material-informed Bayesian
  prior constants for log birth/death rates; death-rate means encode the
  papyrus-to-parchment material transition across the six canonical manuscript
  eras and are aligned to `MANUSCRIPT_EPOCHS_SIX_ERA`.
  Applied across the four
  real-data Bayesian notebooks in `qmd_scripts/core_analysis/04_bayesian/`.

- `constants.TEXT_UND_TEXTWERT_PAUL` --- authoritative *Text und Textwert* Pauline
  apparatus manuscript list (Gregory-Aland IDs) stored as an immutable constant;
  used to validate the pipeline's XML-derived `section_p` classification in
  `manuscript_data_exploration.qmd`.

- `analysis.subset_inference` --- `build_manuscript_subsets`/`fit_manuscript_subset`
  split the cleaned NTVMR data into six canonical subsets (non-lectionaries
  combined, lectionaries, and four per-section non-lectionary analyses) and fit
  each via MLE with per-epoch rates/SEs/95% CIs.

- `analysis.date_density` --- `explode_date_ranges`, `manuscript_date_density`,
  `quantile_resample_dates`, `resample_dates_from_ranges` for weighted KDE over
  manuscript date *ranges* (year-explosion + 1/n weights) instead of midpoints;
  `data_cleaning.add_resampled_year_column` populates the resulting
  `resampledYear` column.
  See `docs/design/KDE_DATE_RANGE_HANDLING.md`.

- `visualization.age_fit_plot.plot_creation_year_fit` and
  `visualization.date_distribution_plots.plot_date_range_kde_comparison` --- shared
  Altair builders for the recurring creation-year/date-range figures, replacing
  duplicated inline plotting code across notebooks.

- `visualization.altair_theme` --- registers the house Altair theme (ptolqual
  palette, Tufte axes) and `save_chart`, the vl-convert export chokepoint;
  Altair is now the only charting library used by the package and every
  notebook (see `docs/design/PLOTLY_TO_ALTAIR_IMPLEMENTATION_PLAN.md`).

- `visualization.bayesian_plots` --- `prior_posterior_chart`,
  `posterior_rates_chart`, `trace_chart`, `ppc_chart`: tested Altair builders
  for the figure archetypes repeated across the four `04_bayesian/` notebooks,
  completing the Plotly→Altair migration for those notebooks.

- `visualization.altair_theme.display_svg` --- renders a chart to static SVG
  (via the same vl-convert path as `save_chart`) instead of an interactive
  `display(...)`.
  Data-heavy charts (per-iteration optimizer histories, bulk
  simulation scatters) now use it in `optimizer_comparison.qmd` and the
  `bulk_inference*`/`03_optimisation_framework` validation notebooks, since
  inlining their full Vega-Lite data as a multi-MB single line was choking
  pandoc's markdown reader during render.

- `inference.bayesian` --- per-family prior loc/scale on `BayesianPriorConfig`,
  in-model parameter constraints on `BayesianModelConfig`, and
  `mle_init_log_rates()` for MLE-warm-started NUTS.

- `qmd_scripts/core_analysis/04_bayesian/` --- four Bayesian inference notebooks
  (Kashouh FamilyK, Kashouh single-epoch, NTVMR single-epoch, NTVMR six-epoch)
  and an optional `gpu` dependency group for ad-hoc CPU-vs-GPU benchmarking
  (not used for routine rendering --- see Changed).

- `scripts/render_cpu_light.slurm`, `scripts/render_cpu_parallel.slurm` ---
  SLURM batch scripts covering all notebooks, including the Bayesian ones, in
  two resource-appropriate buckets (light/serial and embarrassingly-parallel),
  plus `scripts/render_all.sh` to submit them as a dependency chain; see
  `docs/design/GPU_RENDERING_PROTOCOL.md`.

- `utils.derive_worker_seeds()` (JAX-based independent seeding for joblib
  workers) and `utils.format_ordinal()`; `schemas` module (Pydantic v2 input
  validation); `_paths.get_project_root()` for robust path resolution in
  notebooks.

- CI lint job (ruff + type-check) added to GitHub Actions; `CITATION.cff`,
  `CHANGELOG.md`, `CONTRIBUTING.md` provenance files.

- NTVMR single-/multi-epoch notebooks now run six dataset subsets (was one)
  with full per-subset diagnostics and a cross-subset comparison.

### Changed

- **Migrated the numerical/optimization core from PyTorch to JAX**: math
  kernels (`models/math_*`), the MLE optimizer layer (`optimistix`/`optax`
  replacing the PyTorch LBFGS closure), and Bayesian inference (NumPyro NUTS
  replacing Pyro) are now pure JAX, float64, and JIT-compiled.
  The MLE hot path
  is JIT-compiled end-to-end, giving a 65×--10,000× per-call speedup and a
  60×--280× end-to-end fitter speedup on multi-epoch fits; the extinction
  probability integral was replaced with a closed-form analytic expression
  (310× speedup, also autograd- and GPU-compatible).
  `torch`/`pyro-ppl` are no
  longer dependencies.
  Benchmarked CPU vs. real-GPU (A100) execution across the
  JIT MLE hot path and Bayesian NUTS fits (varying sample count, chain count,
  and a 67× larger multi-subset NTVMR model): CPU won every configuration
  tested, by roughly 1.6×--8×, with NUTS's control-flow-heavy tree-building
  the likely cause (suits CPU better than GPU's SIMD-throughput model,
  independent of problem size).
  `scripts/render_gpu.slurm` was removed as a
  result --- the Bayesian notebooks now render on CPU via
  `scripts/render_cpu_light.slurm`.
  See `docs/design/JAX_MIGRATION_BENCHMARKS.md`
  and `docs/design/GPU_RENDERING_PROTOCOL.md` for the numbers.
- `models.math_populations.calculate_populations_log_pmf` is now a public
  helper (per-element log P(Z_T = n_i)); `calculate_populations_log_lik`
  delegates to it.
- Notebook type-checking switched from `pyright` to `basedpyright`.
- All `qmd_scripts/` notebooks renamed for a consistent `<dataset>_<analysis>.qmd`
  / `<nn>_<topic>.qmd` convention; all core-analysis notebooks use
  `get_project_root()` instead of hardcoded relative paths; notebook seeds
  unified to `NOTEBOOK_SEED`/`SIMULATION_SEED` constants.
- CI pytest step no longer uses `continue-on-error: true` (test failures now
  fail the build).
- `_quarto.yml`'s `render:` list no longer excludes the Bayesian (NumPyro/NUTS)
  notebooks --- a plain `quarto render` of the whole site now executes them
  too.
  Use the new `scripts/render_*.slurm` (see Added) to render large
  batches efficiently on HPC instead of a full site render on a laptop.
- `inference.bayesian` --- removed the no-op `BayesianModelConfig.device` and
  `BayesianMCMCConfig.jit_compile` fields (JAX/NumPyro always control the
  backend/JIT themselves); use the `JAX_PLATFORMS` environment variable
  instead.
  `BayesianPriorConfig.resolve_tensors()` dropped its unused
  `device` parameter to match.
- `inference.likelihood` --- the JIT-compiled MLE-hot-path core
  (`_log_likelihood_jit_core`) and the validating `log_likelihood()` front-end
  no longer duplicate the population/age-marginal math; `log_likelihood()` now
  delegates to the same shared core (renamed `_log_likelihood_core`), with
  validation/spine-auto-detection staying in the front-end only.

### Fixed

- `inference.fitting`/`inference._optimizer_runners` --- multi-optimizer fits
  (e.g. the default `("LBFGS", "Adam")`) now warm-start each subsequent
  optimizer from the running best parameters instead of the original initial
  guess, and `fit_birth_death_processes()` returns the globally best-NLL
  attempt's parameters (with `selected_attempt_index` reported consistently)
  instead of whichever attempt happened to run last.
- `visualization.altair_theme.display_svg` --- fixed a `TypeError` raised on
  every call (`a bytes-like object is required, not 'str'`): vl-convert
  returns the SVG mimebundle entry as `str`, but the function buffered it into
  an `io.BytesIO`; switched to `io.StringIO` to match.
- `inference._optimizer_runners` --- convergence thresholds are now
  sample-size invariant: the gradient-norm threshold scales with the number of
  observations and the NLL-improvement checks (LBFGS plateau, Adam/SGD
  patience) use a relative tolerance instead of a fixed absolute one.
  The
  patience (no-improvement) criterion for Adam/SGD now also requires a small
  gradient norm, and the first-order optimizer gained an "already converged at
  the initial point" guard (mirroring LBFGS) so an already-optimal start no
  longer raises a spurious "did not improve" error.
- `inference.uncertainty._invert_observed_fisher` --- a non-positive-definite
  observed Fisher information (e.g. at a saddle point) could invert cleanly
  and silently yield negative variances; positive-definiteness is now checked
  via Cholesky before trusting an inversion, with a warning when none of the
  jitter fallbacks recover it.
  `fit_birth_death_processes()` also warns when
  uncertainty is estimated for a fit that did not converge.
- `inference.fitting.get_crude_parameter_estimates` --- the birth/death-rate
  "shrink toward each other" step computed the death-rate update from the
  already-shrunk birth rate, making the pull asymmetric; both updates now use
  the original (pre-shrink) values.
- `inference._optimizer_runners` --- L-BFGS-B `ftol` was divided by `1e-8`,
  causing scipy to stop after one iteration and report false convergence
  failures on large-NLL (e.g. six-epoch) problems.
- `models.math_extinction.calculate_log_lik_initial_lifetimes_given_extinction`
  --- a missing `as_array=True` on an internal call made the multi-epoch
  combined log-likelihood incorrect (golden value updated).
- `models.mathematical_derivatives.calculate_spine_ages_log_lik_derivatives`
  (pre-JAX-migration) --- interior branch used epoch end time `T` instead of
  manuscript age `t`, giving wrong gradients off epoch boundaries.
- `kashouh_family_k_bayesian_inference.qmd` --- `import jax` ran before
  `from bdpinf import ...`, so the package's CPU-default
  `os.environ.setdefault("JAX_PLATFORMS", "cpu")` never took effect once the
  `gpu` dependency group was installed; the notebook would silently render on
  GPU regardless of intent.
  Fixed by setting the env var directly before
  `import jax`, matching `scripts/bench_jax_jit.py`.
- `analysis.subset_inference` --- zero-variance date ranges no longer crash KDE
  resampling (falls back to `midYear`); per-epoch manuscript counts now use an
  inclusive upper bound so manuscripts dated exactly at the final year aren't
  dropped.
- `visualization.age_fit_plot.plot_creation_year_fit` --- skips the density
  overlay (with a warning) when all observed years are identical, instead of
  rendering it at the wrong scale; density grid no longer evaluates exactly at
  the spine's age (a point mass), which previously produced a spurious spike.
- Several notebooks indexed `BirthDeathProcess` results with DataFrame-style
  boolean masks; replaced with `.surviving_manuscripts`/`.extinct_manuscripts`.
- `BirthDeathProcess.equals()` returned a tensor; callers now get/expect `bool`.
- Simulator could produce ages slightly exceeding `T`; now filtered.
- `data.ntvmr` --- NTVMR requests now send browser-like (Firefox) headers
  instead of urllib's default `Python-urllib/x.y` `User-Agent`, which some
  servers reject; added a `_download_url()` helper (using `Request`/`urlopen`)
  since `urlretrieve` cannot carry custom headers.

### Removed

- `BirthDeathProcess.__getitem__` (dict/DataFrame-style subscripting) --- use
  `.spine_ages`, `.non_spine_ages`, `.surviving_manuscripts`,
  `.extinct_manuscripts`, `.manuscript_records` instead.
- `BirthDeathProcess.__eq__`'s dict-comparison branch.
- `fit_birth_death_processes_bayesian()`'s `unbias` keyword --- pass
  `model_config=BayesianModelConfig(unbias=...)` instead.
- Dead code in `visualization.plotting` (`layout_config`, unused colour
  constants, never-called `apply_tufte_legend`), superseded by the Altair theme.
- `plotly`, `kaleido`, `plotly-stubs` dependencies and the remaining Plotly
  helpers in `visualization.plotting` (`apply_professional_styling`,
  `apply_tufte_axes`, `save_figure`) --- the Plotly→Altair migration is
  complete; use `visualization.altair_theme.save_chart`/`display_svg` instead.
