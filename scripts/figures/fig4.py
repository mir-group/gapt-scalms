"""
Figure 4 — shell-resolved onset of diffusive motion.

  a  Onset temperature of the surface (shell 0) and core (innermost shell) vs
     composition, Ga90Pt10-Ga60Pt40, 597 and 303 atoms. Mean of the three
     replicates; error bar = larger of the propagated fit error and the SEM.
  b  alpha(T) per shell with Boltzmann fits, 597 atoms Ga70Pt30, set2; filled
     circles mark the alpha = 0.5 crossings.

alpha(T) is the log-log slope of the shell median squared displacement vs lag
time (see gapt_scalms.dynamics); onsets are the alpha = 0.5 crossings of the
fitted sigmoids (gapt_scalms.onset). The lower bound on the sigmoid midpoint
is the starting temperature of each heating run: 50 K for Ga90Pt10 and
Ga80Pt20, 300 K otherwise.

Input: data/median_sd/*_heating.csv
Output: figures/fig4/fig4{a,b}.{png,pdf,svg}, figures/fig4/onset_temperatures.csv
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gapt_scalms import config, data
from gapt_scalms.dynamics import alpha_vs_temperature
from gapt_scalms.onset import (ALPHA_ONSET, boltzmann, fit_shells, replicate_mean,
                               temperature_at_alpha)
from gapt_scalms.plotting import (CORE_COLOR, SURFACE_COLOR, composition_label, save,
                                  shell_colors, shell_label)
from gapt_scalms.systems import SETS, SIZES, heating_start_temperature

COMPOSITIONS = ["Ga90Pt10", "Ga80Pt20", "Ga70Pt30", "Ga60Pt40"]
PANEL_SIZES = [597, 303]
MARKERS = {597: "o", 303: "s"}
MS = 8


def alpha_table(set_id, size, composition):
    return alpha_vs_temperature(data.load_table("median_sd", set_id, size, composition,
                                                "heating"))


def onset_table(t0_min=None):
    """All onset fits behind panel a, one row per (size, composition, set, shell)."""
    rows = []
    for size in PANEL_SIZES:
        for comp in COMPOSITIONS:
            lower = heating_start_temperature(comp) if t0_min is None else t0_min
            for set_id in SETS:
                for shell, fit in fit_shells(alpha_table(set_id, size, comp), lower).items():
                    rows.append({"size": size, "composition": comp, "set": set_id,
                                 "shell": shell, "t0_min": lower, **fit})
    return pd.DataFrame(rows)


def region_onsets(onsets, size, shell):
    """
    Replicate mean and error of one shell's onset at each composition, and
    whether the onset lies below the first sampled temperature.
    """
    means, errors, below_window = [], [], []
    for comp in COMPOSITIONS:
        fits = onsets[(onsets["size"] == size) & (onsets["composition"] == comp)
                      & (onsets["shell"] == shell)]
        found = fits[fits["onset"].notna()]
        mean, error = replicate_mean(found["onset"].astype(float),
                                     found["onset_err"].astype(float))
        means.append(mean)
        errors.append(error)
        below_window.append(fits["note"].str.startswith("<").any())
    return np.array(means), np.array(errors), below_window


def panel_a(onsets):
    x = np.arange(len(COMPOSITIONS))
    fig, ax = plt.subplots(figsize=(7, 5))
    for size in PANEL_SIZES:
        core_shell = SIZES[size].num_shells - 1
        # region, shell, colour, connecting line, line drawn in the legend
        for region, shell, color, line, legend_line in (
                ("Core", core_shell, CORE_COLOR, "-", "none"),
                ("Surface", 0, SURFACE_COLOR, "--", "--")):
            means, errors, below_window = region_onsets(onsets, size, shell)
            valid = ~np.isnan(means)
            ax.errorbar(x[valid], means[valid], yerr=np.nan_to_num(errors[valid]),
                        fmt=MARKERS[size], color=color, markersize=MS, fillstyle="none",
                        markeredgewidth=1.5, linewidth=1.8, capsize=4, linestyle=legend_line,
                        label=f"{region} — {SIZES[size].diameter_nm} nm")
            ax.plot(x[valid], means[valid], line, color=color, linewidth=1.8, zorder=1)

            if region == "Surface":
                # onset below the first sampled temperature: downward arrow
                for i in np.flatnonzero(below_window):
                    ax.annotate("", xy=(x[i], 210), xytext=(x[i], 250),
                                arrowprops=dict(arrowstyle="->", color=color, lw=2))
                    ax.plot(x[i], 250, MARKERS[size], color=color, markersize=MS,
                            fillstyle="none", markeredgewidth=1.5, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels([composition_label(c, upright=False) for c in COMPOSITIONS],
                       fontsize=18)
    ax.tick_params(axis="both", labelsize=18)
    ax.set_ylabel("Diffusive transition temp. (K)", fontsize=18)
    ax.set_xlabel("Composition", fontsize=18)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_ylim(bottom=180)
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 2, 1, 3]   # core 2.7, core 2.1, surface 2.7, surface 2.1
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              fontsize=16, loc="lower right", ncol=1)
    fig.tight_layout()
    return fig


def panel_b(set_id="set2", size=597, composition="Ga70Pt30"):
    alpha = alpha_table(set_id, size, composition)
    fits = fit_shells(alpha, heating_start_temperature(composition))
    num_shells = SIZES[size].num_shells
    colors = shell_colors(num_shells)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axhline(0.0, color="0.55", linestyle=":", linewidth=1.2, zorder=0)
    ax.axhline(1.0, color="0.55", linestyle=":", linewidth=1.2, zorder=0)
    ax.axhline(ALPHA_ONSET, color="0.35", linestyle="--", linewidth=1.2, zorder=0)
    for shell in range(num_shells):
        s = alpha[alpha["shell"] == shell].sort_values("temperature")
        T = s["temperature"].to_numpy(float)
        ax.plot(T, s["alpha"], "o", color=colors[shell], alpha=0.35, markersize=5, zorder=2)
        fit = fits[shell]
        if "T0" not in fit:
            continue
        p = [fit[k] for k in ("A1", "A2", "T0", "dT")]
        T_fine = np.linspace(T[0], T[-1], 500)
        ax.plot(T_fine, boltzmann(T_fine, *p), "-", color=colors[shell], linewidth=2.4,
                label=shell_label(shell), zorder=3)
        t_on = float(temperature_at_alpha(ALPHA_ONSET, *p))
        if np.isfinite(t_on):
            ax.plot([t_on], [ALPHA_ONSET], marker="o", color=colors[shell], markersize=7,
                    markeredgecolor="white", markeredgewidth=1.2, zorder=5)
            ax.vlines(t_on, -0.08, ALPHA_ONSET, color=colors[shell], linestyle="--",
                      linewidth=1.2, alpha=0.7, zorder=1)

    ax.set_xlabel("Temperature (K)", fontsize=18)
    ax.set_ylabel(r"Power-law exponent  $\alpha$", fontsize=18)
    ax.tick_params(axis="both", labelsize=18)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_ylim(-0.08, 1.18)
    ax.legend(fontsize=16, loc="lower right", framealpha=0.9)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=config.DEFAULT_FIGURES_DIR / "fig4",
                   help="output folder")
    args = p.parse_args()
    out = Path(args.out)

    onsets = onset_table()
    out.mkdir(parents=True, exist_ok=True)
    cols = ["size", "composition", "set", "shell", "t0_min", "onset", "onset_err",
            "mc_undefined_frac", "A1", "A2", "T0", "dT", "at_bound", "note"]
    onsets[cols].to_csv(out / "onset_temperatures.csv", index=False)
    print(f"Saved -> {out / 'onset_temperatures.csv'}")

    for name, fig in (("fig4a", panel_a(onsets)), ("fig4b", panel_b())):
        save(fig, out / name, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
