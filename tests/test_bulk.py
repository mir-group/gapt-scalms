"""Bulk E-V scans and convex hull (SI Figs. 1 and 2)."""

from pathlib import Path

import numpy as np
import pandas as pd

from gapt_scalms.bulk import PHASES, formation_energies, load_ev, lower_hull

REF = Path(__file__).parent / "reference"


def test_ev_scans_complete():
    ev = load_ev()
    assert list(ev["phase"].unique()) == PHASES
    assert (ev.groupby("phase", observed=True).size() == 21).all()


def test_formation_energies_match_reference():
    ref = pd.read_csv(REF / "si_fig2_hull.csv")
    new = formation_energies(load_ev())
    assert list(new["phase"]) == list(ref["phase"])
    for col in ("Emin_dft", "Emin_allegro", "dEf_dft", "dEf_allegro"):
        np.testing.assert_allclose(new[col], ref[col], atol=1e-8, err_msg=col)


def test_hull_numbers_quoted_in_si():
    hull = formation_energies(load_ev())
    err = (hull["dEf_allegro"] - hull["dEf_dft"]).abs() * 1000
    assert np.isclose(err.iloc[1:-1].mean(), 1.77, atol=0.005)
    assert np.isclose(err.max(), 3.29, atol=0.005)
    assert len(lower_hull(hull["x_Pt"], hull["dEf_dft"])) == len(PHASES)


def test_lower_hull_drops_point_above():
    x = [0.0, 0.5, 1.0, 0.25]
    y = [0.0, -1.0, 0.0, 0.0]          # (0.25, 0) lies above the segment to (0.5, -1)
    assert sorted(lower_hull(x, y)) == [0, 1, 2]
