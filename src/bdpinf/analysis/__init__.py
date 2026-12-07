"""Analysis helpers for notebook and report workflows."""

from .age_density_frames import age_density_frame, rate_frame
from .multi_epoch_recovery import (
    run_single_rate_replicate,
    run_two_rate_replicate,
    run_zero_birth_replicate,
)
from .single_epoch_recovery import run_single_epoch_recovery_replicate
from .spike_detection import (
    bootstrap_percentile_ci,
    compute_ci_width_table,
    select_extreme_replicates,
    select_max_ci_times,
)
from .validation_helpers import (
    FitModelConfig,
    build_hist_bins,
    density_histogram,
    fit_single_model,
    iqr_plotting_subset,
    proportion_not_at_upper,
    robust_y_max,
    theoretical_age_density,
)

__all__ = [
    "FitModelConfig",
    "age_density_frame",
    "bootstrap_percentile_ci",
    "build_hist_bins",
    "compute_ci_width_table",
    "density_histogram",
    "fit_single_model",
    "iqr_plotting_subset",
    "proportion_not_at_upper",
    "rate_frame",
    "robust_y_max",
    "run_single_epoch_recovery_replicate",
    "run_single_rate_replicate",
    "run_two_rate_replicate",
    "run_zero_birth_replicate",
    "select_extreme_replicates",
    "select_max_ci_times",
    "theoretical_age_density",
]
