"""
Shell-resolved atomic mobility along the heating ramp.

At each temperature T a 250 ps window of the heating run centred on T is
sampled every 5 ps, and every snapshot is onion-peeled. For a lag tau the
squared displacement |r(t + tau) - r(t)|^2 of each atom is taken over all
origins t in the window, and assigned to the shell the atom occupied at t
(Lagrangian membership). The median over atoms and origins gives MedSD(tau)
per shell, and the diffusive exponent alpha is the slope of
log MedSD vs log tau over tau = 10-150 ps.

Positions are used as dumped (wrapped). The NP sits at the centre of a 75 A
box and the MD removes centre-of-mass translation and rotation every step,
so no unwrapping is needed.
"""

import numpy as np
import pandas as pd

from . import timeline
from .shells import peel_shells

LAG_TIMES_PS = (10, 15, 20, 30, 40, 50, 60, 75, 90, 100, 125, 150)
SNAPSHOT_SPACING = 5     # frames (ps) between snapshots
HALF_WINDOW = 125        # frames (ps) either side of the target temperature


def temperature_ladder(t_start):
    """Temperatures sampled along a heating run starting at *t_start*."""
    first = 325 if t_start == 300 else int(t_start) + 50
    return list(range(first, 751, 25)) + [773]


def window_snapshots(pipeline, start, end, num_shells, spacing=SNAPSHOT_SPACING):
    """
    Onion-peeled snapshots, frame -> DataFrame. Rows are sorted by atom id so
    that the same row is the same atom in every snapshot.
    """
    snapshots = {}
    for frame in range(start, end + 1, spacing):
        atoms = peel_shells(pipeline, frame, num_shells, positions=True)
        snapshots[frame] = atoms.sort_values("id", kind="stable").reset_index(drop=True)
    return snapshots


def squared_displacements(snapshots, lag):
    """
    Squared displacements over *lag* frames from every origin in *snapshots*,
    labelled by the shell at the origin. Origins whose end frame is outside the
    window are skipped.
    """
    parts = []
    for origin in sorted(snapshots):
        if origin + lag not in snapshots:
            continue
        start, end = snapshots[origin], snapshots[origin + lag]
        displacement = end[["x", "y", "z"]].to_numpy() - start[["x", "y", "z"]].to_numpy()
        parts.append(pd.DataFrame({
            "shell": start["shell"].to_numpy(),          # shell at the origin
            "sd": (displacement ** 2).sum(axis=1),
        }))
    if not parts:
        return pd.DataFrame(columns=["shell", "sd"])
    return pd.concat(parts, ignore_index=True)


def median_sd_at_temperature(pipeline, temperature, t_start, num_shells,
                             lags=LAG_TIMES_PS):
    """
    MedSD(lag) per shell at one temperature of the heating run.

    The window is clamped to the end of the ramp (773 K), so near 773 K it is
    shorter and the longest lags have fewer origins or none.
    """
    last = timeline.heating_frame(timeline.T_HIGH, t_start)
    centre = timeline.heating_frame(temperature, t_start)
    snaps = window_snapshots(pipeline, max(0, centre - HALF_WINDOW),
                             min(last, centre + HALF_WINDOW), num_shells)
    rows = []
    for lag in lags:
        sd = squared_displacements(snaps, lag)
        if sd.empty:
            continue
        for shell, median in sd.groupby("shell")["sd"].median().items():
            if median > 0:
                rows.append({"temperature": temperature, "shell": int(shell),
                             "lag_time_ps": lag, "median_sd_A2": median})
    table = pd.DataFrame(rows, columns=["temperature", "shell", "lag_time_ps", "median_sd_A2"])
    return table.sort_values(["shell", "lag_time_ps"], kind="stable", ignore_index=True)


def loglog_slope(lags, median_sd):
    """Least-squares slope of log MedSD vs log lag."""
    return float(np.polyfit(np.log(lags), np.log(median_sd), 1)[0])


def alpha_vs_temperature(median_sd):
    """Diffusive exponent per (temperature, shell) from a median-SD table."""
    rows = []
    for (T, shell), curve in median_sd.groupby(["temperature", "shell"]):
        if len(curve) >= 2:
            alpha = loglog_slope(curve["lag_time_ps"].to_numpy(float),
                                 curve["median_sd_A2"].to_numpy())
        else:
            alpha = np.nan
        rows.append({"temperature": T, "shell": shell, "alpha": alpha})
    return pd.DataFrame(rows)
