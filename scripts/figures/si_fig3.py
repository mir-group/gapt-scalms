"""
SI Figure 3 — shell-resolved onset of diffusive motion, 597 atoms Ga70Pt30,
replicate 1 (set2).

  a  Median squared displacement vs lag time per shell, on 12 temperatures of
     the heating ramp (every other temperature of the ladder, endpoints kept),
     with slope-1 (Fickian) and slope-0 (caged) guides. At 773 K the window is
     clamped to the end of the ramp, so the longest lag is 125 ps.
  b  alpha(T) per shell, measured (left) and with the Boltzmann fits and their
     alpha = 0.5 crossings (right). Same fits as Fig. 4.

Input: data/median_sd/median_sd_set2_597_Ga70Pt30_heating.csv
Output: figures/si_fig3/si_fig3{a,b}.{png,pdf}
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gapt_scalms import config, data
from gapt_scalms.dynamics import alpha_vs_temperature
from gapt_scalms.onset import boltzmann, fit_shells
from gapt_scalms.plotting import save, shell_colors, shell_label
from gapt_scalms.systems import SIZES, heating_start_temperature

SET_ID, SIZE, COMPOSITION = "set2", 597, "Ga70Pt30"
NROWS, NCOLS = 4, 3


def panel_a(median_sd):
    temps_all = np.sort(median_sd["temperature"].unique())
    idx = np.unique(np.round(np.linspace(0, len(temps_all) - 1, NROWS * NCOLS)).astype(int))
    temps = temps_all[idx]
    num_shells = SIZES[SIZE].num_shells
    colors = shell_colors(num_shells)

    fig, axes = plt.subplots(NROWS, NCOLS, figsize=(11, 11), sharex=True, sharey=True)
    for i, (T, ax) in enumerate(zip(temps, axes.ravel())):
        sub = median_sd[median_sd["temperature"] == T]
        for shell in range(num_shells):
            s = sub[sub["shell"] == shell].sort_values("lag_time_ps")
            if not s.empty:
                ax.loglog(s["lag_time_ps"], s["median_sd_A2"], "o-", color=colors[shell],
                          label=shell_label(shell), markersize=4)
        ref = np.sort(sub["lag_time_ps"].unique()).astype(float)
        ax.loglog(ref, ref * 0.1, "k--", alpha=0.4, label="_nolegend_")
        ax.loglog(ref, np.ones_like(ref), "k:", alpha=0.4, label="_nolegend_")
        if i == 0:
            ax.text(ref.max(), ref.max() * 0.16, "slope 1 (diffusive)", ha="right",
                    va="bottom", size=12, color="0.35")
            ax.text(ref.max(), 1.2, "slope 0 (solid)", ha="right", va="bottom", size=12,
                    color="0.35")
        ax.text(0.04, 0.94, f"{T} K", transform=ax.transAxes, size=18, ha="left", va="top")
        ax.grid(True, which="both", linestyle="-", alpha=0.3)
        ax.tick_params(labelsize=14, which="major")
        row, col = divmod(i, NCOLS)
        if col == 0:
            ax.set_ylabel(r"Median SD ($\AA^2$)", size=14)
        if row == NROWS - 1:
            ax.set_xlabel("Lag time (ps)", size=14)

    fig.suptitle("Median SD vs lag time: shell-by-shell onset of diffusive motion",
                 size=20, y=0.99)
    fig.text(0.5, 0.962, r"2.7 nm, Ga$_{70}$Pt$_{30}$ - Replicate 1", ha="center",
             va="top", size=15)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.928), ncol=3,
               fontsize=14)
    return fig


def panel_b(median_sd):
    alpha = alpha_vs_temperature(median_sd)
    fits = fit_shells(alpha, heating_start_temperature(COMPOSITION))
    num_shells = SIZES[SIZE].num_shells
    colors = shell_colors(num_shells)

    fig, (ax_raw, ax_fit) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for shell in range(num_shells):
        s = alpha[alpha["shell"] == shell].sort_values("temperature")
        T, a = s["temperature"].to_numpy(float), s["alpha"].to_numpy()
        ax_raw.plot(T, a, "o-", color=colors[shell], label=shell_label(shell), markersize=6)
        ax_fit.plot(T, a, "o", color=colors[shell], alpha=0.35, markersize=5)
        fit = fits[shell]
        if fit["onset"] is None:
            continue
        T_fine = np.linspace(T.min(), T.max(), 400)
        ax_fit.plot(T_fine, boltzmann(T_fine, fit["A1"], fit["A2"], fit["T0"], fit["dT"]),
                    "-", color=colors[shell], linewidth=2)
        ax_fit.axvline(fit["onset"], color=colors[shell], linestyle="--", alpha=0.6,
                       linewidth=1.2)

    for ax, tag in ((ax_raw, "Measured"), (ax_fit, "Boltzmann fits")):
        ax.axhline(1.0, color="k", linestyle="--", alpha=0.4, linewidth=1)
        ax.axhline(0.0, color="k", linestyle=":", alpha=0.4, linewidth=1)
        ax.text(0.03, 0.96, tag, transform=ax.transAxes, size=16, ha="left", va="top")
        ax.set_xlabel("Temperature (K)", size=18)
        ax.tick_params(labelsize=18)
        ax.grid(True, linestyle="--", alpha=0.3)
    ax_raw.set_ylabel(r"Power-law exponent $\alpha$", size=18)

    lines = [rf"{shell_label(sh)}: $T_{{\alpha=0.5}}$ = {f['onset']:.0f} $\pm$ "
             rf"{f['onset_err']:.0f} K" for sh, f in fits.items() if f["onset"] is not None]
    ax_fit.text(0.97, 0.05, "\n".join(lines), transform=ax_fit.transAxes, size=12,
                ha="right", va="bottom",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="0.7"))

    fig.suptitle("Shell diffusivity onset temperature", size=25, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    handles, labels = ax_raw.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=3,
               fontsize=14)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=config.DEFAULT_FIGURES_DIR / "si_fig3",
                   help="output folder")
    args = p.parse_args()
    median_sd = data.load_table("median_sd", SET_ID, SIZE, COMPOSITION, "heating")
    for name, make in (("si_fig3a", panel_a), ("si_fig3b", panel_b)):
        fig = make(median_sd)
        save(fig, Path(args.out) / name, formats=("png", "pdf"))
        plt.close(fig)


if __name__ == "__main__":
    main()
