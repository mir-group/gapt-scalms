"""
Shell-resolved Ga/Pt composition.

Per-frame counts come from :func:`shell_composition`; everything downstream
(time averages, replicate statistics, merged core regions) works on the
resulting long-form ``frames`` tables, so it needs no trajectories.
"""

import pandas as pd

from .systems import GA_TYPE, PT_TYPE, nominal_pt_percent

FRAME_COLUMNS = ["frame", "shell", "n_Ga", "n_Pt", "n_total", "pt_fraction", "ga_fraction"]


def shell_composition(atoms):
    """
    Ga/Pt counts per shell for one frame.

    *atoms* is the output of :func:`gapt_scalms.shells.peel_shells`.
    Fractions are rounded to 3 decimals, as in the CSVs in data/
    """
    by_type = pd.crosstab(atoms["shell"], atoms["type"])
    counts = pd.DataFrame({
        "n_Ga": by_type.get(GA_TYPE, 0),
        "n_Pt": by_type.get(PT_TYPE, 0),
    })
    counts["n_total"] = counts["n_Ga"] + counts["n_Pt"]
    counts["pt_fraction"] = (counts["n_Pt"] / counts["n_total"]).map(_round3)
    counts["ga_fraction"] = (1.0 - counts["pt_fraction"]).map(_round3)
    return counts


def _round3(x):
    # Python's round(), not numpy's: they differ on ties such as 1/80 = 0.0125.
    return round(x, 3)


def time_average(frames):
    """
    Per-shell mean over frames (one trajectory).

    The ``*_std`` columns are frame-to-frame fluctuations within that
    trajectory, not the spread across replicates.
    """
    stats = frames.groupby("shell").agg(
        n_Ga_mean=("n_Ga", "mean"),
        n_Pt_mean=("n_Pt", "mean"),
        n_total_mean=("n_total", "mean"),
        pt_fraction_mean=("pt_fraction", "mean"),
        pt_fraction_std=("pt_fraction", "std"),
        ga_fraction_mean=("ga_fraction", "mean"),
        ga_fraction_std=("ga_fraction", "std"),
    )
    return stats.round(3)


def delta_pt_profile(frames_by_set, composition):
    """
    Delta Pt (percentage points vs. nominal) per shell, across replicates.

    Each replicate is first time-averaged, then the mean and standard
    deviation are taken across replicates.

    Returns a DataFrame indexed by shell with columns ``mean`` and ``std``.
    """
    per_set = pd.concat(
        [time_average(f)["pt_fraction_mean"] for f in frames_by_set], axis=1)
    return pd.DataFrame({
        "mean": per_set.mean(axis=1) * 100 - nominal_pt_percent(composition),
        "std": per_set.std(axis=1) * 100,
    })


def merge_shells(frames, groups):
    """
    Pool raw counts of several shells into one region per frame.

    *groups* maps shell index -> region label; shells not in *groups* are
    dropped. ``pt_fraction`` is recomputed from the pooled counts (unrounded).
    """
    df = frames[frames["shell"].isin(groups)].copy()
    df["region"] = df["shell"].map(groups)
    pooled = df.groupby(["frame", "region"])[["n_Ga", "n_Pt", "n_total"]].sum().reset_index()
    pooled["pt_fraction"] = pooled["n_Pt"] / pooled["n_total"]
    return pooled


def delta_pt_timeseries(frames_by_set, composition, groups):
    """
    Delta Pt vs frame per region, across replicates.

    Returns long-form ``frame, region, mean, std`` (percentage points); mean
    and std are taken across replicates at each frame.
    """
    pooled = pd.concat(
        [merge_shells(f, groups).assign(set=i) for i, f in enumerate(frames_by_set)],
        ignore_index=True,
    )
    stats = (
        pooled.groupby(["frame", "region"])["pt_fraction"]
        .agg(mean="mean", std="std")
        .reset_index()
    )
    stats["mean"] = stats["mean"] * 100 - nominal_pt_percent(composition)
    stats["std"] = stats["std"] * 100
    return stats
