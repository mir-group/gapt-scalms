"""Fig. 2 numbers against the reference values in tests/reference/."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gapt_scalms import data
from gapt_scalms.composition import delta_pt_profile, delta_pt_timeseries
from gapt_scalms.systems import SETS

REF = Path(__file__).parent / "reference"


def load(size, composition, label):
    return [data.load_frames("pt_vs_shell", s, size, composition, label) for s in SETS]


@pytest.mark.parametrize("panel,size,composition",
                         list(pd.read_csv(REF / "fig2ab_profiles.csv")
                              [["panel", "size", "composition"]].drop_duplicates()
                              .itertuples(index=False)))
def test_profiles(panel, size, composition):
    ref = pd.read_csv(REF / "fig2ab_profiles.csv")
    ref = ref[(ref["panel"] == panel) & (ref["size"] == size)
              & (ref["composition"] == composition)].set_index("shell")
    prof = delta_pt_profile(load(size, composition, "ss_last5ns"), composition)
    np.testing.assert_allclose(prof["mean"], ref["mean"], atol=1e-10)
    np.testing.assert_allclose(prof["std"], ref["std"], atol=1e-10)


def test_fig2d_timeseries():
    ref = pd.read_csv(REF / "fig2d_timeseries.csv")
    groups = {0: 0, 1: 1, 2: 2, 3: 2, 4: 2}
    for segment, label in (("rampup", "rampup"), ("ss_full", "ss_full")):
        ts = delta_pt_timeseries(load(597, "Ga20Pt80", label), "Ga20Pt80", groups)
        merged = ref[ref["segment"] == segment].merge(
            ts, left_on=["frame", "shell"], right_on=["frame", "region"],
            suffixes=("_ref", ""))
        assert len(merged) == (ref["segment"] == segment).sum()
        np.testing.assert_allclose(merged["mean"], merged["mean_ref"], atol=1e-10)
        np.testing.assert_allclose(merged["std"], merged["std_ref"], atol=1e-10)
