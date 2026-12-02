"""
SI Figure 4 — Lindemann check of the Fig. 4 diffusion onsets.

  a  Median local Lindemann index per shell vs temperature, 597 atoms,
     Ga80Pt20, Ga70Pt30 (the system of Fig. 4b) and Ga60Pt40, replicate 1
     (set2), like Fig. 4b. Filled circles: T_L, where each curve first
     crosses the 0.15 threshold (dashed); dotted lines: T(alpha=0.5) of each
     shell in the same run. 773 K is left out: its window is clamped to the end of the
     ramp (125 ps), and the index of a liquid shrinks with the window.
  b  Lindemann melting temperature T_L (threshold 0.15) against T(alpha=0.5)
     for every shell, size and composition of Fig. 4. T_L: replicate mean +-
     SEM; T(alpha=0.5): as in Fig. 4a.

Also prints the agreement for thresholds 0.10 and 0.15 and the 100 ps window.

Input: data/lindemann/*_heating.csv, data/median_sd/*_heating.csv
Output: figures/si_fig4/si_fig4{a,b}.{png,pdf,svg}
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fig4
from gapt_scalms import config, data
from gapt_scalms.lindemann import THRESHOLD, melting_temperatures
from gapt_scalms.onset import replicate_mean
from gapt_scalms.plotting import composition_label, save, shell_colors, shell_label
from gapt_scalms.systems import SETS, SIZES
from gapt_scalms.timeline import T_HIGH

FS = 18
# Panel b is placed centred below panel a, both scaled by the same factor
# (b at B_WIDTH / A_WIDTH of the width of a). Its square axes have the size of
# the central axes of a, and sit off-centre by as much as those do, so that
# the two line up. Lengths in inches.
A_WIDTH, A_HEIGHT = 15.0, 4.2
A_TITLE = 0.5              # extra height for the title of a
B_WIDTH, B_AXES, B_BOTTOM, B_TOP = 5.8, 4.50, 0.80, 0.15
B_AXES_OFFSET = 0.396      # centre of the central axes of a, right of the figure centre

COMP_COLORS = {"Ga90Pt10": "#2ca02c", "Ga80Pt20": "#9467bd", "Ga70Pt30": "#e65100",
               "Ga60Pt40": "#1f77b4"}


def lindemann_tables(size, composition):
    return [data.load_table("lindemann", s, size, composition, "heating") for s in SETS]


def comparison(onsets, threshold=THRESHOLD, column="lindemann_median"):
    """One row per (size, composition, shell): T_L and T(alpha=0.5), replicate means."""
    rows = []
    for size in fig4.PANEL_SIZES:
        for comp in fig4.COMPOSITIONS:
            per_set = [melting_temperatures(t, threshold, column)
                       for t in lindemann_tables(size, comp)]
            for shell in range(SIZES[size].num_shells):
                tl = np.array([m[shell] for m in per_set])
                fits = onsets[(onsets["size"] == size) & (onsets["composition"] == comp)
                              & (onsets["shell"] == shell)]
                ta, ta_err = replicate_mean(fits["onset"].astype(float),
                                            fits["onset_err"].astype(float))
                rows.append({"size": size, "composition": comp, "shell": shell,
                             "T_L": np.nanmean(tl),
                             "T_L_sem": np.nanstd(tl, ddof=1) / np.sqrt(np.isfinite(tl).sum()),
                             "T_alpha": ta, "T_alpha_err": ta_err})
    return pd.DataFrame(rows)


def panel_a(onsets, set_id="set2", size=597,
            compositions=("Ga80Pt20", "Ga70Pt30", "Ga60Pt40")):
    num_shells = SIZES[size].num_shells
    colors = shell_colors(num_shells)
    fig, axes = plt.subplots(1, len(compositions), figsize=(A_WIDTH, A_HEIGHT + A_TITLE),
                             sharey=True)
    for ax, comp in zip(axes, compositions):
        table = data.load_table("lindemann", set_id, size, comp, "heating")
        melting = melting_temperatures(table)
        table = table[table["temperature"] < T_HIGH]
        for shell in range(num_shells):
            curve = table[table["shell"] == shell]
            ax.plot(curve["temperature"], curve["lindemann_median"], "o-", ms=3,
                    color=colors[shell], label=shell_label(shell))
            ax.plot(melting[shell], THRESHOLD, "o", ms=8, color=colors[shell],
                    markeredgecolor="k", markeredgewidth=0.6, zorder=5)
            onset = onsets[(onsets["size"] == size) & (onsets["composition"] == comp)
                           & (onsets["set"] == set_id) & (onsets["shell"] == shell)]
            ax.axvline(onset["onset"].item(), color=colors[shell], linestyle=":",
                       linewidth=1.3)
        ax.axhline(THRESHOLD, color="gray", linestyle="--", linewidth=0.9)
        ax.set_title(f"{composition_label(comp, upright=False)}, {SIZES[size].diameter_nm} nm",
                     fontsize=FS)
        ax.set_xlabel("Temperature (K)", fontsize=FS)
        ax.tick_params(labelsize=FS)
        ax.set_ylim(0, 0.45)
    axes[0].set_ylabel("Local Lindemann index", fontsize=FS)
    axes[0].legend(fontsize=FS - 4, loc="upper left")
    fig.suptitle("Lindemann criterion analysis", size=24)
    fig.tight_layout()         # leaves room for the suptitle
    return fig


def panel_b(table):
    height = B_BOTTOM + B_AXES + B_TOP
    fig = plt.figure(figsize=(B_WIDTH, height))
    left = B_WIDTH / 2 + B_AXES_OFFSET - B_AXES / 2
    ax = fig.add_axes([left / B_WIDTH, B_BOTTOM / height, B_AXES / B_WIDTH, B_AXES / height])
    lims = (240, 640)
    ax.plot(lims, lims, color="gray", linewidth=1, zorder=0)
    for (size, comp), g in table.groupby(["size", "composition"]):
        ax.errorbar(g["T_alpha"], g["T_L"], xerr=g["T_alpha_err"], yerr=g["T_L_sem"],
                    fmt=fig4.MARKERS[size], color=COMP_COLORS[comp], fillstyle="none",
                    markersize=7, markeredgewidth=1.3, capsize=2, linewidth=1)
    for comp, color in COMP_COLORS.items():
        ax.plot([], [], "o", color=color, label=composition_label(comp, upright=False))
    for size, marker in fig4.MARKERS.items():
        ax.plot([], [], marker, color="k", fillstyle="none",
                label=f"{SIZES[size].diameter_nm} nm")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")
    ticks = np.arange(300, 601, 100)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel(r"$T_{\alpha=0.5}$ (K)", fontsize=FS)
    ax.set_ylabel(r"$T_\mathrm{L}$ (K)", fontsize=FS)
    ax.tick_params(labelsize=FS)
    ax.legend(fontsize=FS - 4, loc="upper left")
    return fig


def text_numbers(onsets):
    print("\nT_L vs T(alpha=0.5), all shells, sizes and compositions (replicate means):")
    for column, window in (("lindemann_median", "250 ps"), ("lindemann_median_100ps", "100 ps")):
        for threshold in (0.10, 0.15):
            t = comparison(onsets, threshold, column)
            d = t["T_L"] - t["T_alpha"]
            print(f"  threshold {threshold:.2f}, {window} window: r = "
                  f"{np.corrcoef(t['T_L'], t['T_alpha'])[0, 1]:.3f}, mean T_L - T_alpha = "
                  f"{d.mean():+.0f} K, mean |diff| = {d.abs().mean():.0f} K")
    t = comparison(onsets).set_index(["size", "composition", "shell"])
    print("\nSurface-core separation (K), T_L / T(alpha=0.5):")
    for size in fig4.PANEL_SIZES:
        core = SIZES[size].num_shells - 1
        for comp in fig4.COMPOSITIONS:
            gap = t.loc[(size, comp, core)] - t.loc[(size, comp, 0)]
            print(f"  {SIZES[size].diameter_nm} nm {comp}: {gap['T_L']:.0f} / {gap['T_alpha']:.0f}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=config.DEFAULT_FIGURES_DIR / "si_fig4",
                   help="output folder")
    args = p.parse_args()
    onsets = fig4.onset_table()
    for name, fig in (("si_fig4a", panel_a(onsets)),
                      ("si_fig4b", panel_b(comparison(onsets)))):
        save(fig, Path(args.out) / name)
        plt.close(fig)
    text_numbers(onsets)


if __name__ == "__main__":
    main()
