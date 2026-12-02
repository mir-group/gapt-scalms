"""
Surface ensembles and neighbor tracking on real trajectories reproduce the
shipped CSVs. Skipped unless trajectory_root is configured.
"""

import pandas as pd
import pytest

from gapt_scalms import config, data

pytestmark = [
    pytest.mark.trajectories,
    pytest.mark.skipif(not config.has_path("trajectory_root"), reason="trajectories not configured"),
]


@pytest.mark.parametrize("set_id,size,composition", [
    ("set2", 303, "Ga70Pt30"),
    ("set3", 129, "Ga90Pt10"),
])
def test_surface_ensembles_reproduce_csv(set_id, size, composition):
    from ovito.io import import_file

    from gapt_scalms.surface import surface_ensembles_over_frames
    from gapt_scalms.systems import trajectory_files

    frames = list(range(15000, 15200, 10))
    pipeline = import_file(trajectory_files(set_id, size, composition, ("ss",)))
    new = surface_ensembles_over_frames(pipeline, frames)
    ref = data.load_frames("surface_ensembles", set_id, size, composition, "ss_last5ns")
    ref = ref[ref["frame"].isin(frames)].reset_index(drop=True)
    pd.testing.assert_frame_equal(new, ref)


def test_neighbor_tracking_reproduces_csv():
    from ovito.io import import_file

    from gapt_scalms.neighbors import load_tracked, track_neighbors
    from gapt_scalms.systems import trajectory_files

    frames = list(range(7200, 7220))
    pipeline = import_file(trajectory_files("set2", 129, "Ga10Pt90", ("ss",)))
    new = track_neighbors(pipeline, frames, [7, 114, 108])
    ref = load_tracked(data.frames_path("neighbor_tracking", "set2", 129, "Ga10Pt90",
                                        "ss_7to8ns"))
    ref = ref[ref["frame"].isin(frames)].reset_index(drop=True)
    pd.testing.assert_frame_equal(new, ref)
