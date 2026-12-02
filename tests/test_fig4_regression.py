"""Fig. 4 onset fits against the reference values in tests/reference/."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gapt_scalms import data
from gapt_scalms.dynamics import alpha_vs_temperature
from gapt_scalms.onset import fit_shells, replicate_mean

import fig4  # scripts/figures, see conftest.py

REF = Path(__file__).parent / "reference"


def published():
    return pd.read_csv(REF / "fig4_published_fits.csv")


@pytest.mark.parametrize("size,composition,set_id",
                         list(published()[["size", "composition", "set"]]
                              .drop_duplicates().itertuples(index=False)))
def test_fits_reproduce_published_with_legacy_bound(size, composition, set_id):
    ref = published()
    ref = ref[(ref["size"] == size) & (ref["composition"] == composition)
              & (ref["set"] == set_id)].set_index("shell")
    alpha = alpha_vs_temperature(data.load_table("median_sd", set_id, size, composition,
                                                 "heating"))
    fits = fit_shells(alpha, t0_min=300.0)
    for shell, r in ref.iterrows():
        f = fits[shell]
        assert f["onset"] == r["onset"] and f["onset_err"] == r["onset_err"]
        assert [round(f["A1"], 3), round(f["A2"], 3), round(f["T0"], 1), round(f["dT"], 1)] \
            == [r["A1"], r["A2"], r["T0"], r["dT"]]


def test_only_ga90pt10_surface_changes_with_correct_bound():
    ref = published().set_index(["size", "composition", "set", "shell"])
    new = fig4.onset_table().set_index(["size", "composition", "set", "shell"])
    changed = new.index[(new["onset"] != ref["onset"]) | (new["onset_err"] != ref["onset_err"])]
    assert {(c, sh) for _, c, _, sh in changed} == {("Ga90Pt10", 0)}


def test_caption_gaps():
    # Fig. 4 caption: surface-core separation 242 / 227 K at Ga80Pt20 and
    # 35 / 22 K at Ga60Pt40 (2.7 / 2.1 nm)
    t = fig4.onset_table()
    def mean(size, comp, shell):
        s = t[(t["size"] == size) & (t["composition"] == comp) & (t["shell"] == shell)]
        return replicate_mean(s["onset"], s["onset_err"])[0]
    gap = {(size, comp): mean(size, comp, {597: 4, 303: 3}[size]) - mean(size, comp, 0)
           for size in (597, 303) for comp in ("Ga80Pt20", "Ga60Pt40")}
    assert np.isclose(gap[597, "Ga80Pt20"], 241.6, atol=0.1)
    assert np.isclose(gap[303, "Ga80Pt20"], 227.1, atol=0.1)
    assert np.isclose(gap[597, "Ga60Pt40"], 34.8, atol=0.1)
    assert np.isclose(gap[303, "Ga60Pt40"], 22.5, atol=0.1)
