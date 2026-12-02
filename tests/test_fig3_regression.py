"""Fig. 3 numbers against the reference values in tests/reference/."""

from pathlib import Path

import numpy as np
import pandas as pd

from gapt_scalms import data
from gapt_scalms.composition import merge_shells

import fig3  # scripts/figures, see conftest.py

REF = Path(__file__).parent / "reference"


def test_fig3a_replicate_values():
    ref = pd.read_csv(REF / "fig3a_crystalline_fraction.csv")
    ref["pt_pct"] = ref["composition"].str.split("Pt").str[1].astype(int)
    new = fig3.crystalline_fraction_end_of_quench()
    m = ref.merge(new, on=["pt_pct", "set"], suffixes=("_ref", ""))
    assert len(m) == len(ref) == 30
    np.testing.assert_allclose(m["cryst_frac"], m["cryst_frac_ref"], atol=1e-15)


def test_core_composition_is_shells_below_subsurface():
    ref = pd.read_csv(REF / "fig3_core_composition.csv")
    for r in ref.itertuples():
        f = data.load_frames("pt_vs_shell", r.set, r.size, "Ga40Pt60", "rampdown_last5ns")
        core = merge_shells(f, {sh: "core" for sh in range(2, 5)})
        assert np.isclose(core["pt_fraction"].mean(), r.pt_fraction, atol=1e-12)
        assert np.isclose(core["n_total"].mean(), r.n_core, atol=1e-9)


def test_quench_window_is_20K():
    # 20 K of quench at every rate: 100, 200, 400 samples of 10 ps
    for rate, n in ((20.0, 100), (10.0, 200), (5.0, 400)):
        f = data.load_frames("crystalline_fraction", "set2", 129, "Ga20Pt80", f"quench{rate:g}")
        step_K = f["frame"].diff().iloc[1] / 1000 * rate
        assert int(round(fig3.SMOOTH_K / step_K)) == n


def test_fig3d_duc_matrix():
    fig = fig3.panel_d()
    matrix = fig.axes[0].images[0].get_array().filled(0) + fig.axes[0].images[1].get_array().filled(0)
    assert matrix.shape == (5, 6)
    # GaPt2 and Ga3Pt5 rows, as printed in the panel
    np.testing.assert_allclose(matrix[2].round(1), [12.5, 20.4, 16.1, 3.0, 0.8, 1.1])
    np.testing.assert_allclose(matrix[1].round(1), [8.1, 3.0, 9.4, 21.1, 5.8, 10.6])
