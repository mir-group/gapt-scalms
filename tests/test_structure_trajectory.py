"""
PTM crystalline fraction and core RDF inputs on real trajectories reproduce
the shipped CSVs. Skipped unless the trajectory roots are configured.
"""

import numpy as np
import pandas as pd
import pytest

from gapt_scalms import config, data

pytestmark = pytest.mark.trajectories


@pytest.mark.skipif(not config.has_path("trajectory_root"), reason="trajectories not configured")
@pytest.mark.parametrize("size,composition,label,files,frames", [
    (597, "Ga40Pt60", "full", ("full",), range(0, 1000, 100)),
    (129, "Ga20Pt80", "quench10", ("quench", 10.0), range(0, 100, 10)),
])
def test_crystalline_fraction(size, composition, label, files, frames):
    from ovito.io import import_file

    from gapt_scalms.structure import crystalline_fraction
    from gapt_scalms.systems import quench_trajectory_files, trajectory_files

    paths = (trajectory_files("set2", size, composition, ("rampup", "ss", "rampdown"))
             if files[0] == "full" else
             quench_trajectory_files("set2", size, composition, files[1]))
    pipeline = import_file(paths)
    new = [crystalline_fraction(pipeline, f) for f in frames]
    ref = data.load_frames("crystalline_fraction", "set2", size, composition, label)
    ref = ref.set_index("frame").loc[list(frames), "crystalline_fraction"].to_numpy()
    # values are atom counts / N; the CSV round trip can change the last bit
    np.testing.assert_allclose(new, ref, rtol=1e-12, atol=0)


@pytest.mark.skipif(not config.has_path("large_np_root"),
                    reason="1936-atom trajectories not configured")
def test_1936_shells_reproduce_csv():
    from ovito.io import import_file

    from gapt_scalms.composition import FRAME_COLUMNS, shell_composition
    from gapt_scalms.shells import peel_shells
    from gapt_scalms.systems import trajectory_files

    frames = [18651, 18661, 18671]
    pipeline = import_file(trajectory_files("set4", 1936, "Ga40Pt60", ("rampdown",)))
    new = pd.concat([shell_composition(peel_shells(pipeline, f, 5)).reset_index().assign(frame=f)
                     for f in frames], ignore_index=True)[FRAME_COLUMNS]
    ref = data.load_frames("pt_vs_shell", "set4", 1936, "Ga40Pt60", "rampdown_last5ns")
    pd.testing.assert_frame_equal(new, ref[ref["frame"].isin(frames)].reset_index(drop=True))
