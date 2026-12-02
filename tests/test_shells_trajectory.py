"""
Onion-peeling on real trajectories reproduces the shipped CSVs.

Skipped unless trajectory_root is configured (see config.example.toml).
"""

import pandas as pd
import pytest

from gapt_scalms import config, data

pytestmark = [
    pytest.mark.trajectories,
    pytest.mark.skipif(not config.has_path("trajectory_root"), reason="trajectories not configured"),
]


@pytest.mark.parametrize("size,segment,label,frames", [
    (129, "ss", "ss_last5ns", range(15000, 15200, 10)),
    (597, "rampup", "rampup", range(0, 200, 10)),
])
def test_peel_reproduces_csv(size, segment, label, frames):
    from ovito.io import import_file

    from gapt_scalms.composition import FRAME_COLUMNS, shell_composition
    from gapt_scalms.shells import peel_shells
    from gapt_scalms.systems import get_size, trajectory_files

    pipeline = import_file(trajectory_files("set2", size, "Ga20Pt80", (segment,)))
    num_shells = get_size(size).num_shells
    new = pd.concat(
        [shell_composition(peel_shells(pipeline, f, num_shells)).reset_index().assign(frame=f)
         for f in frames], ignore_index=True)[FRAME_COLUMNS]
    ref = data.load_frames("pt_vs_shell", "set2", size, "Ga20Pt80", label)
    ref = ref[ref["frame"].isin(frames)].reset_index(drop=True)
    pd.testing.assert_frame_equal(new, ref)
