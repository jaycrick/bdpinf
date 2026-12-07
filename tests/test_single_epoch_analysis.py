"""Tests for single-epoch analysis helper utilities."""

import numpy as np
import pandas as pd

from bdpinf.analysis.single_epoch import extract_alive_ages
from bdpinf.process import BirthDeathProcess


class TestSingleEpochAnalysis:
    """Test single-epoch analysis helpers."""

    def test_extract_alive_ages_sorts_by_spine_flag(self) -> None:
        simulation_df = pd.DataFrame(
            {
                "creation_time": [100.0, 50.0, 10.0],
                "death_time": [np.nan, np.nan, 80.0],
                "is_spine": [False, True, False],
            },
        )
        process = BirthDeathProcess(
            creation_times=[100.0, 50.0],
            epoch_end_times=200.0,
            records=simulation_df,
        )

        ages = extract_alive_ages(process, time_span=200.0)
        # Alive rows are creation times [50.0, 100.0] after spine-first sorting.
        assert np.allclose(ages, np.array([150.0, 100.0], dtype=np.float64))
