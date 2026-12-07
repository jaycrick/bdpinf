"""Altair chart code for the validation notebooks and documentation.

Private to bdpinf's own notebooks: nothing here is part of the public API,
``import bdpinf`` never imports it, and it needs the ``docs`` dependency group
(``altair``, ``vl-convert-python``).
"""

from .age_density_plots import scenario_panel as scenario_panel
from .age_density_plots import scenario_row as scenario_row
from .altair_theme import PTOLQUAL as PTOLQUAL
from .altair_theme import display_svg as display_svg
from .altair_theme import save_chart as save_chart
from .likelihood_plots import likelihood_surface_chart as likelihood_surface_chart
from .likelihood_plots import profile_likelihood_chart as profile_likelihood_chart
from .splitting_plots import (
    plot_conditioned_trajectories as plot_conditioned_trajectories,
)
from .splitting_plots import (
    plot_empirical_population_mean as plot_empirical_population_mean,
)
