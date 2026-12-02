"""
Figure 3 — core structure and chemical ordering (panels a, c-bottom, d, f).

  a  Crystalline fraction (PTM FCC + HCP + BCC) vs composition, 597 atoms,
     Ga90Pt10 ... Ga0Pt100. Per replicate: mean over the last 50 samples
     (100 ps apart) of the full run, i.e. the last 5 ns of the quench
     (about 400 -> 300 K). Points are replicates; bars are mean +- std.
  c  Crystalline fraction vs temperature during the quench of the 129-atom
     Ga20Pt80 NP (set2) at 20, 10 and 5 K/ns. Single runs: line and band are
     the rolling mean and +-1 std over a 20 K window of that one run.
  d  DUC (density-based unsupervised classifier) assignment of the core Ga
     atoms of Ga40Pt60 at 597 and 1936 atoms, per replicate: percent of core
     Ga carrying each ordered-phase label, pooled over the last 5 ns of the
     quench. The labels come from the classifier run, which is not part of
     this repository; data/duc/ holds the resulting percentages.
  f  Partial RDFs (Pt-Pt, Ga-Pt, Ga-Ga) of the NP core (atoms left after
     peeling two shells) of Ga40Pt60 at 597 and 1936 atoms (set4, last 5 ns of
     the quench), against bulk GaPt2 and Ga3Pt5 at 300 K. Each curve is scaled
     to its own maximum; only peak positions are compared.

Also prints the core compositions quoted in the text (core = shells 2 and
deeper, last 5 ns of the quench).

Input: data/crystalline_fraction/, data/duc/, data/prdf/,
       data/pt_vs_shell/*_Ga40Pt60_rampdown_last5ns_frames.csv
Output: figures/fig3/fig3{a,c,d,f}.{png,pdf,svg}
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from gapt_scalms import config, data
from gapt_scalms.composition import merge_shells
from gapt_scalms.plotting import save
from gapt_scalms.systems import (BULK_PHASES, COMPOSITIONS, QUENCH_RATES_K_PER_NS, SETS,
                                 nominal_pt_percent)
from gapt_scalms.timeline import NS_PER_FRAME, T_HIGH

FS = 18
LAST_SAMPLES = 50          # 50 x 100 ps = last 5 ns of the quench
SMOOTH_K = 20.0            # 3c rolling window, in K of the quench
QUENCH_COLORS = {20.0: "#2ca02c", 10.0: "#ff7f0e", 5.0: "#1f77b4"}
DUC_LABELS = {"GaPt": "GaPt", "Ga3Pt5": "Ga$_3$Pt$_5$", "GaPt2": "GaPt$_2$",
              "GaPt3 cubic": "GaPt$_3$\ncubic", "GaPt3 tetragonal": "GaPt$_3$\ntetragonal"}
DUC_CMAPS = {597: "Purples", 1936: "Greens"}     # each size in the colour of its main phase in Fig. 3e
DUC_STYLE = {"axes.linewidth": 2.4, "xtick.major.size": 6, "ytick.major.size": 6,
             "xtick.major.width": 2.4, "ytick.major.width": 2.4}


def crystalline_fraction_end_of_quench():
    rows = []
    for comp in list(COMPOSITIONS) + ["Ga0Pt100"]:
        for s in SETS:
            f = data.load_frames("crystalline_fraction", s, 597, comp, "full")
            rows.append({"pt_pct": nominal_pt_percent(comp), "set": s,
                         "cryst_frac": f["crystalline_fraction"].tail(LAST_SAMPLES).mean()})
    return pd.DataFrame(rows)


def panel_a():
    fs = 22
    df = crystalline_fraction_end_of_quench()
    stats = df.groupby("pt_pct")["cryst_frac"].agg(mean="mean", std="std").reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.errorbar(stats["pt_pct"], stats["mean"], yerr=stats["std"], fmt="_", color="#7bafd4",
                markersize=22, markeredgewidth=2.5, capsize=5, capthick=2, linewidth=2,
                zorder=2, label="mean ± std")
    pts = sorted(df["pt_pct"].unique())
    for pt in pts:
        vals = df[df["pt_pct"] == pt]["cryst_frac"].values
        ax.scatter(pt + np.linspace(-0.6, 0.6, len(vals)), vals, color="#1a3a6b", s=40,
                   zorder=4, linewidths=0)
    ax.axhline(0, color="gray", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.set_xticks(pts)
    ax.set_xticklabels([str(p) for p in pts], fontsize=fs)
    ax.set_xlabel(r"$\mathrm{Ga}_{100-x}\mathrm{Pt}_x$", fontsize=fs)
    ax.set_ylabel("Crystalline fraction", fontsize=fs)
    ax.tick_params(axis="y", labelsize=fs)
    ax.set_xlim(5, 105)
    ax.set_ylim(-0.02, 0.42)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.05))
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    replicate = Line2D([0], [0], marker="o", color="w", markerfacecolor="#1a3a6b",
                       markersize=7, label="replicate")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=[replicate] + handles, labels=["replicate"] + labels,
              fontsize=fs - 8, framealpha=0.9, loc="upper left")
    fig.tight_layout()
    return fig


def panel_c(composition="Ga20Pt80"):
    fs = 22
    fig, ax = plt.subplots(figsize=(7, 3))
    for rate in QUENCH_RATES_K_PER_NS:
        f = data.load_frames("crystalline_fraction", "set2", 129, composition,
                             f"quench{rate:g}")
        T = T_HIGH - rate * f["frame"] * NS_PER_FRAME
        step_K = f["frame"].diff().iloc[1] * NS_PER_FRAME * rate
        win = max(3, int(round(SMOOTH_K / step_K)))
        s = f["crystalline_fraction"]
        mean = s.rolling(win, center=True, min_periods=1).mean()
        std = s.rolling(win, center=True, min_periods=1).std().fillna(0.0)
        ax.fill_between(T, (mean - std).clip(lower=0), mean + std,
                        color=QUENCH_COLORS[rate], alpha=0.20, linewidth=0)
        ax.plot(T, mean, color=QUENCH_COLORS[rate], linewidth=1.5, label=f"{rate:g} K/ns")
    ax.set_xlim(773, 300)
    ax.set_ylim(0, 0.10)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.05))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.01))
    ax.xaxis.set_major_locator(ticker.MultipleLocator(100))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(50))
    ax.tick_params(axis="both", labelsize=fs)
    ax.set_xlabel("Temperature (K)", fontsize=fs)
    ax.set_ylabel("Crystalline\nfraction", fontsize=fs)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(title="Quench rate", title_fontsize=fs - 8, fontsize=fs - 8, framealpha=0.9,
              ncol=3, loc="upper center", columnspacing=1.2, handlelength=1.5,
              borderpad=0.3, labelspacing=0.2)
    fig.tight_layout()
    return fig


def panel_d():
    df = pd.read_csv(config.data_dir() / "duc" / "duc_core_structure.csv")
    rows = list(dict.fromkeys(df["structure"]))
    cols = list(dict.fromkeys(zip(df["diameter"], df["replica"], df["n_atoms"])))
    matrix = (df.pivot_table(index="structure", columns=["diameter", "replica", "n_atoms"],
                             values="core_percentage")
              .loc[rows, cols].to_numpy())
    vmax = max(1.0, matrix.max())
    with plt.rc_context(DUC_STYLE):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for size, cmap_name in DUC_CMAPS.items():
            # one colour map per size, from 20 % of its range so 0 is not white
            cmap = LinearSegmentedColormap.from_list(
                cmap_name, plt.get_cmap(cmap_name)(np.linspace(0.2, 1.0, 256)))
            cmap.set_bad(alpha=0.0)
            sized = np.where([c[2] == size for c in cols], matrix, np.nan)
            ax.imshow(sized, cmap=cmap, vmin=0, vmax=vmax, aspect=0.8)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:.1f}%", ha="center", va="center", fontsize=16,
                    color="white" if value / vmax >= 0.55 else "black")
        ax.set_xticks(range(len(cols)))
        # 19/18 pt and default label padding rather than 22/20 and -23: tuned for the
        # narrower Nimbus Sans, those overflow in the default DejaVu Sans
        ax.set_xticklabels([f"{d}\n{r}" for d, r, _ in cols], fontsize=18)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([DUC_LABELS[r] for r in rows], fontsize=20)
        ax.set_xlabel("Nanoparticle trajectory", fontsize=22)
        ax.set_ylabel("Core structure concentration\n(end of quench)", fontsize=19)
        ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.25, alpha=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
    return fig


def panel_f():
    fs = 22
    pairs = [("PtPt", "Pt-Pt", "silver"), ("GaPt", "Ga-Pt", "black"), ("GaGa", "Ga-Ga", "teal")]
    series = [(None, "-", "NP core"), ("gapt2", "--", r"GaPt$_2$ bulk"),
              ("ga3pt5", ":", r"Ga$_3$Pt$_5$ bulk")]
    bulk = {}
    for phase in BULK_PHASES:
        bulk[phase] = pd.read_csv(config.data_dir() / "prdf" / f"prdf_bulk_{phase}.csv")

    fig, axes = plt.subplots(3, 2, figsize=(7, 5), sharex=True, sharey="row")
    for col, size in enumerate((597, 1936)):
        core = pd.read_csv(config.data_dir() / "prdf" /
                           f"prdf_core_set4_{size}_Ga40Pt60_rampdown_last5ns.csv")
        for row, (pair, pair_label, color) in enumerate(pairs):
            ax = axes[row, col]
            for phase, ls, _ in series:
                df = core if phase is None else bulk[phase]
                g = df[f"g_{pair}_mean"]
                ax.plot(df["r"], g / g.max(), color=color, linestyle=ls, linewidth=1.8)
            ax.set_xlim(2, 6)
            ax.set_xticks([2, 3, 4, 5, 6])
            ax.tick_params(labelsize=fs - 2)
            ax.set_ylim(-0.05, 1.45)        # headroom for the pair label
            ax.set_yticks([0, 1])
            if col == 0:
                ax.text(0.02, 0.97, pair_label, transform=ax.transAxes, ha="left", va="top",
                        fontsize=fs - 2)
            if row == 2:
                ax.set_xlabel("r (Å)", fontsize=fs)
            if row == 1 and col == 0:
                ax.set_ylabel("g(r) (normalized)", fontsize=fs)
    handles = [Line2D([], [], color="k", linestyle=ls, linewidth=1.8) for _, ls, _ in series]
    fig.legend(handles, [label for _, _, label in series], loc="upper center", ncol=3,
               frameon=False, fontsize=fs - 6, handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def text_numbers():
    """Core Pt content quoted in 'Core Structure and Chemical Ordering'."""
    print("\nCore Pt (atoms below the sub-surface), Ga40Pt60, last 5 ns of the quench:")
    for size, sets in ((597, ("set3", "set4")), (1936, SETS)):
        vals = []
        for s in sets:
            f = data.load_frames("pt_vs_shell", s, size, "Ga40Pt60", "rampdown_last5ns")
            core = merge_shells(f, {sh: "core" for sh in range(2, 5)})
            vals.append(core["pt_fraction"].mean() * 100)
        print(f"  {size} atoms, {', '.join(sets)}: " + ", ".join(f"{v:.1f}" for v in vals)
              + f" -> {np.mean(vals):.1f} ± {np.std(vals, ddof=1):.1f} at.% Pt")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=config.DEFAULT_FIGURES_DIR / "fig3", help="output folder")
    args = p.parse_args()
    for name, make, kw in (("fig3a", panel_a, {"bbox_inches": "tight"}),
                           ("fig3c", panel_c, {"bbox_inches": "tight"}),
                           ("fig3d", panel_d, {"bbox_inches": "tight"}),
                           ("fig3f", panel_f, {})):
        fig = make()
        save(fig, Path(args.out) / name, **kw)
        plt.close(fig)
    text_numbers()


if __name__ == "__main__":
    main()
