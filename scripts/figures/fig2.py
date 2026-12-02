"""
Figure 2 — radial elemental segregation.

  a  Delta Pt vs shell, 597 atoms, five compositions, last 5 ns at 773 K
  b  Delta Pt vs shell, Ga20Pt80, 129/303/597 atoms, last 5 ns at 773 K
  c  Delta Pt of the surface shell vs time (heating + hold), 597 atoms
  d  Delta Pt of surface, sub-surface and core vs time, 597 atoms Ga20Pt80

Delta Pt is the shell Pt at.% minus the nominal Pt at.%. Error bars and bands
are the std across the three replicates (set2/3/4). In c and d, mean
and std are smoothed with a centred 10-sample (100 ps) rolling window.

Input: data/pt_vs_shell/*_{ss_last5ns,rampup,ss_full}_frames.csv
Output: figures/fig2/fig2{a,b,c,d}.{png,pdf,svg}
"""

import argparse

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd

from gapt_scalms import config, data, timeline
from gapt_scalms.composition import delta_pt_profile, delta_pt_timeseries
from gapt_scalms.plotting import (COMPOSITION_COLORS, FS_LABEL, FS_LEGEND, SIZE_COLORS,
                                  SIZE_MARKERS, composition_label, save, shell_label,
                                  size_label)
from gapt_scalms.systems import SETS

COMPOSITIONS = ["Ga10Pt90", "Ga30Pt70", "Ga50Pt50", "Ga70Pt30", "Ga90Pt10"]
ROLL = 10   # samples (every 10 ps) -> 100 ps


def load(size, composition, label):
    return [data.load_frames("pt_vs_shell", s, size, composition, label) for s in SETS]


def profile_axes(ax, num_shells, ylim):
    ax.set_xticks(range(num_shells))
    ax.set_xticklabels([shell_label(i) for i in range(num_shells)],
                       rotation=0, ha="center", fontsize=FS_LABEL)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_ylabel("ΔPt concentration (%)", fontsize=FS_LABEL)
    ax.tick_params(axis="y", labelsize=FS_LABEL)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(5))


def panel_a():
    fig, ax = plt.subplots(figsize=(7, 5))
    num_shells = 0
    for comp in COMPOSITIONS:
        prof = delta_pt_profile(load(597, comp, "ss_last5ns"), comp)
        num_shells = max(num_shells, len(prof))
        ax.errorbar(prof.index.values, prof["mean"], yerr=prof["std"], fmt="o-",
                    color=COMPOSITION_COLORS[comp], capsize=4, capthick=1.2,
                    linewidth=1.6, markersize=5, label=composition_label(comp))
    profile_axes(ax, num_shells, (-15, 20))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(5))
    ax.legend(framealpha=0.9, fontsize=FS_LEGEND, loc="lower right", ncol=2,
              columnspacing=0.8)
    fig.tight_layout()
    return fig


def panel_b(composition="Ga20Pt80"):
    fig, ax = plt.subplots(figsize=(7, 5))
    num_shells = 0
    for size in (129, 303, 597):
        prof = delta_pt_profile(load(size, composition, "ss_last5ns"), composition)
        num_shells = max(num_shells, len(prof))
        ax.errorbar(prof.index.values, prof["mean"], yerr=prof["std"],
                    fmt=f"{SIZE_MARKERS[size]}-", color=SIZE_COLORS[size], capsize=4,
                    capthick=1.2, linewidth=1.6, markersize=7, label=size_label(size))
    profile_axes(ax, num_shells, (-15, 22))
    ax.legend(framealpha=0.9, fontsize=FS_LEGEND, loc="upper left")
    fig.tight_layout()
    return fig


def heating_and_hold(size, composition, groups):
    """Delta Pt time series over the heating ramp followed by the full hold."""
    parts = []
    for label, segment in (("rampup", "rampup"), ("ss_full", "ss")):
        ts = delta_pt_timeseries(load(size, composition, label), composition, groups)
        ts["time_ns"] = timeline.frame_to_time_ns(ts["frame"], segment)
        parts.append(ts)
    return pd.concat(parts, ignore_index=True)


def smooth(series):
    return series.rolling(ROLL, center=True, min_periods=1).mean()


def time_axes(ax, ylim):
    t_hold = timeline.segment_offset_ns("ss")
    t_end = timeline.segment_offset_ns("rampdown")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.axvline(t_hold, color="black", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Time (ns)", fontsize=FS_LABEL)
    ax.set_ylabel("ΔPt concentration (%)", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_LABEL)
    ax.set_xlim(0, t_end)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(10))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(5))
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(5))

    # Temperature on top: three points on the ramp, then the end of the hold.
    temps = [400, 600, 773]
    top = ax.twiny()
    top.set_xlim(0, t_end)
    top.set_xticks([timeline.rampup_time_ns(T) for T in temps] + [t_end])
    top.set_xticklabels([str(T) for T in temps] + ["773"], fontsize=FS_LABEL,
                        rotation=0, ha="center")
    top.set_xlabel("Temperature (K)", fontsize=FS_LABEL)
    top.xaxis.set_minor_locator(ticker.NullLocator())


def plot_band(ax, ts, color, label):
    ts = ts.sort_values("time_ns")
    mean, std = smooth(ts["mean"]), smooth(ts["std"])
    ax.plot(ts["time_ns"], mean, color=color, linewidth=1.5, label=label)
    ax.fill_between(ts["time_ns"], mean - std, mean + std, color=color, alpha=0.15)


def panel_c():
    fig, ax = plt.subplots(figsize=(7, 5))
    for comp in COMPOSITIONS:
        ts = heating_and_hold(597, comp, {0: "surface"})
        plot_band(ax, ts, COMPOSITION_COLORS[comp], composition_label(comp))
    time_axes(ax, (-15, 10))
    ax.legend(framealpha=0.9, fontsize=FS_LEGEND, loc="upper right", ncol=2,
              columnspacing=0.8)
    fig.tight_layout()
    return fig


def panel_d(composition="Ga20Pt80"):
    # 597 atoms: shells 2-4 (Core 1-3) pooled into one core region
    groups = {0: "surface", 1: "subsurface", 2: "core", 3: "core", 4: "core"}
    regions = [("surface", "Surface", "#e41a1c"),
               ("subsurface", "Sub-surface", "#ff7f00"),
               ("core", "Core (shells 1–3)", "#984ea3")]
    ts = heating_and_hold(597, composition, groups)
    fig, ax = plt.subplots(figsize=(7, 5))
    for region, label, color in regions:
        plot_band(ax, ts[ts["region"] == region], color, label)
    time_axes(ax, (-15, 20))
    ax.legend(framealpha=0.9, fontsize=FS_LEGEND, loc="upper left")
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=config.DEFAULT_FIGURES_DIR / "fig2",
                   help="output folder")
    args = p.parse_args()
    for name, make in (("fig2a", panel_a), ("fig2b", panel_b),
                       ("fig2c", panel_c), ("fig2d", panel_d)):
        fig = make()
        save(fig, f"{args.out}/{name}")
        plt.close(fig)


if __name__ == "__main__":
    main()
