"""
Median squared displacement on real trajectories reproduces the shipped
tables. Skipped unless the trajectory roots are configured.
"""

import numpy as np
import pandas as pd
import pytest

from gapt_scalms import config, data


@pytest.mark.trajectories
@pytest.mark.parametrize("set_id,size,composition,temperature", [
    ("set2", 597, "Ga70Pt30", 575),
    ("set2", 597, "Ga70Pt30", 773),      # window clamped at the end of the ramp
    ("set3", 303, "Ga90Pt10", 275),      # heating run from 50 K
])
def test_median_sd_reproduces_table(set_id, size, composition, temperature):
    from ovito.io import import_file

    from gapt_scalms.dynamics import median_sd_at_temperature
    from gapt_scalms.systems import (LOW_T_HEATING_START, get_size,
                                     heating_start_temperature, heating_trajectory_files)

    needs = (config.has_path("low_t_heating_root") if composition in LOW_T_HEATING_START
             else config.has_path("trajectory_root"))
    if not needs:
        pytest.skip("trajectories not configured")

    pipeline = import_file(heating_trajectory_files(set_id, size, composition))
    new = median_sd_at_temperature(pipeline, temperature,
                                   heating_start_temperature(composition),
                                   get_size(size).num_shells)
    ref = data.load_table("median_sd", set_id, size, composition, "heating")
    ref = ref[ref["temperature"] == temperature].reset_index(drop=True)
    pd.testing.assert_frame_equal(new[["temperature", "shell", "lag_time_ps"]],
                                  ref[["temperature", "shell", "lag_time_ps"]])
    np.testing.assert_allclose(new["median_sd_A2"], ref["median_sd_A2"], rtol=1e-12)
