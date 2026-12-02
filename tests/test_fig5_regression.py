"""Fig. 5 numbers against the reference values in tests/reference/."""

from pathlib import Path

import numpy as np
import pandas as pd

from gapt_scalms import data
from gapt_scalms.neighbors import jaccard, load_tracked, neighbor_stability

import fig5  # scripts/figures, see conftest.py

REF = Path(__file__).parent / "reference"


def test_fig5a_monomer_pct():
    ref = pd.read_csv(REF / "fig5a_monomer_pct_303.csv").set_index("composition")
    new = fig5.monomer_pct_vs_composition(303).set_index("composition").loc[ref.index]
    for col in ref.columns:
        scale = np.sqrt(3 / 2) if col.endswith("_std") else 1.0
        np.testing.assert_allclose(new[col], ref[col] * scale, atol=1e-10, err_msg=col)


def test_fig5c_jaccard_and_cn():
    ref = pd.read_csv(REF / "fig5c_jaccard.csv")
    tracked = load_tracked(data.frames_path("neighbor_tracking", "set2", 129, "Ga10Pt90",
                                            "ss_7to8ns"))
    new = neighbor_stability(tracked)
    m = ref.merge(new, left_on=["Atom_ID", "Frame"], right_on=["id", "frame"])
    assert len(m) == len(ref) == len(new)
    np.testing.assert_allclose(m["jaccard"], m["Jaccard"], atol=1e-12)
    assert (m["cn"] == m["CN"]).all()
    assert (m["n_Pt"] == m["pCN_pt"]).all()


def test_jaccard():
    assert jaccard({1, 2, 3}, {2, 3, 4}) == 0.5
    assert jaccard((), ()) == 1.0
