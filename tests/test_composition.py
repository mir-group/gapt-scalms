import numpy as np
import pandas as pd

from gapt_scalms.composition import (delta_pt_profile, delta_pt_timeseries, merge_shells,
                                     shell_composition)


def atoms(shells_types):
    return pd.DataFrame([(i, s, t) for i, (s, t) in enumerate(shells_types)],
                        columns=["id", "shell", "type"])


def test_shell_composition_counts():
    comp = shell_composition(atoms([(0, 1), (0, 2), (0, 2), (1, 2)]))
    assert comp.loc[0, ["n_Ga", "n_Pt", "n_total"]].tolist() == [1, 2, 3]
    assert comp.loc[0, "pt_fraction"] == 0.667
    assert comp.loc[1, "pt_fraction"] == 1.0
    assert comp.loc[1, "ga_fraction"] == 0.0


def test_shell_composition_rounds_like_python():
    # 1/80 = 0.0125: Python rounds to 0.013, numpy's round gives 0.012
    comp = shell_composition(atoms([(0, 2)] + [(0, 1)] * 79))
    assert comp.loc[0, "pt_fraction"] == 0.013


def frames(rows):
    return pd.DataFrame(rows, columns=["frame", "shell", "n_Ga", "n_Pt", "n_total",
                                       "pt_fraction", "ga_fraction"])


def test_merge_shells_pools_counts():
    f = frames([(0, 0, 1, 1, 2, 0.5, 0.5), (0, 1, 0, 3, 3, 1.0, 0.0),
                (0, 2, 1, 0, 1, 0.0, 1.0)])
    pooled = merge_shells(f, {1: "core", 2: "core"})
    assert pooled[["n_Pt", "n_total"]].values.tolist() == [[3, 4]]
    assert pooled["pt_fraction"].item() == 0.75


def test_delta_pt_across_replicates():
    # Two replicates, one shell, constant in time: 80% and 90% Pt
    reps = [frames([(0, 0, 2, 8, 10, 0.8, 0.2), (10, 0, 2, 8, 10, 0.8, 0.2)]),
            frames([(0, 0, 1, 9, 10, 0.9, 0.1), (10, 0, 1, 9, 10, 0.9, 0.1)])]
    prof = delta_pt_profile(reps, "Ga20Pt80")
    assert np.isclose(prof.loc[0, "mean"], 5.0)
    assert np.isclose(prof.loc[0, "std"], np.std([80, 90], ddof=1))
    ts = delta_pt_timeseries(reps, "Ga20Pt80", {0: "surface"})
    assert np.allclose(ts["mean"], 5.0)
