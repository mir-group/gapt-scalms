"""
Shell-resolved local Lindemann index along the heating ramp.

At each temperature of the ladder, the same 250 ps window used for the
mobility analysis (gapt_scalms.dynamics) is read frame by frame (1 ps). The
partners of an atom are its neighbours within ``cutoff`` in the first frame
of the window, and the atom's index is the mean over its partners of the
relative fluctuation of their distance over the window,

    delta_i = < std_t(r_ij) / mean_t(r_ij) >_j

Atoms are assigned to the shell they occupy in the first frame (Lagrangian,
as for the displacements). In a liquid the index keeps growing with the
window length, so the window is kept identical to the one of Fig. 4.

The melting temperature T_L of a shell is where the median index of the shell
first crosses a threshold, linearly interpolated between ladder temperatures.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import timeline
from .dynamics import HALF_WINDOW
from .shells import peel_shells

CUTOFF = 3.5             # Angstrom, same as the coordination numbers
THRESHOLD = 0.15
SHORT_HALF_WINDOW = 50   # frames; 100 ps window for the sensitivity check


def positions_by_id(pipeline, frame):
    """Positions of *frame* as an (N, 3) array, rows sorted by atom id."""
    data = pipeline.compute(frame)
    order = np.argsort(data.particles.identifiers)
    return np.asarray(data.particles.positions)[order]


def neighbor_pairs(positions, cutoff=CUTOFF):
    """Index pairs (i < j) closer than *cutoff*, as a (P, 2) array."""
    return np.array(sorted(cKDTree(positions).query_pairs(cutoff)), dtype=int).reshape(-1, 2)


def lindemann_per_atom(trajectory, pairs):
    """
    Local Lindemann index of every atom.

    *trajectory* is (frames, N, 3) with a fixed atom order; *pairs* lists the
    partner pairs. Atoms without partners get NaN.
    """
    i, j = pairs[:, 0], pairs[:, 1]
    r = np.linalg.norm(trajectory[:, i] - trajectory[:, j], axis=2)
    q = r.std(axis=0) / r.mean(axis=0)
    n = trajectory.shape[1]
    total = np.bincount(i, q, n) + np.bincount(j, q, n)
    count = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
    with np.errstate(invalid="ignore"):
        return total / count


def lindemann_at_temperature(pipeline, temperature, t_start, num_shells):
    """
    Mean and median local Lindemann index per shell at one ladder temperature,
    for the 250 ps window and (columns ``*_100ps``) the central 100 ps of it.
    """
    last = timeline.heating_frame(timeline.T_HIGH, t_start)
    centre = timeline.heating_frame(temperature, t_start)
    start, end = max(0, centre - HALF_WINDOW), min(last, centre + HALF_WINDOW)

    shells = peel_shells(pipeline, start, num_shells).sort_values("id")["shell"].to_numpy()
    trajectory = np.array([positions_by_id(pipeline, f) for f in range(start, end + 1)])
    pairs = neighbor_pairs(trajectory[0])
    mid = len(trajectory) // 2
    short = trajectory[max(0, mid - SHORT_HALF_WINDOW): mid + SHORT_HALF_WINDOW + 1]
    delta = {"": lindemann_per_atom(trajectory, pairs),
             "_100ps": lindemann_per_atom(short, pairs)}

    rows = []
    for shell in np.unique(shells):
        in_shell = shells == shell
        row = {"temperature": temperature, "shell": int(shell), "n_atoms": int(in_shell.sum())}
        for suffix, d in delta.items():
            row[f"lindemann_mean{suffix}"] = np.nanmean(d[in_shell])
            row[f"lindemann_median{suffix}"] = np.nanmedian(d[in_shell])
        rows.append(row)
    return pd.DataFrame(rows)


def crossing_temperature(T, value, threshold=THRESHOLD):
    """
    First temperature where *value* reaches *threshold*, linearly interpolated.
    NaN if it never does, or if it is already above at the first temperature.
    """
    T, value = np.asarray(T, float), np.asarray(value, float)
    above = np.flatnonzero(value >= threshold)
    if above.size == 0 or above[0] == 0:
        return np.nan
    k = above[0]
    return T[k - 1] + (threshold - value[k - 1]) * (T[k] - T[k - 1]) / (value[k] - value[k - 1])


def melting_temperatures(table, threshold=THRESHOLD, column="lindemann_median"):
    """T_L per shell from one run's Lindemann table, as {shell: T_L}."""
    out = {}
    for shell, g in table.sort_values("temperature").groupby("shell"):
        out[int(shell)] = crossing_temperature(g["temperature"], g[column], threshold)
    return out
