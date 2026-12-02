"""
SI Figure 2 — convex hull of the bulk Ga-Pt phases, DFT (PBE+D3) vs the
Allegro model, with the Allegro - DFT residual below.

Formation energies are computed by gapt_scalms.bulk from the lowest energy of
each phase's volume scan. Also prints the MAE over the six compounds and checks
that every phase lies on the DFT lower convex envelope, i.e. that the dashed
line joining them is the hull.

Input: data/bulk_energies/bulk_energies_ev.csv
Output: figures/si_fig2/si_fig2.{png,pdf,svg}
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gapt_scalms import config
from gapt_scalms.bulk import formation_energies, load_ev, lower_hull
from gapt_scalms.plotting import save

FS = 18         # axis labels and ticks
FS_TEXT = 14    # phase labels and legend
LABELS = ["Ga", "Ga$_5$Pt", "Ga$_7$Pt$_3$", "Ga$_2$Pt", "GaPt", "GaPt$_2$", "GaPt$_3$", "Pt"]
# label offsets (dx, dy, ha) in points; Ga7Pt3 and Ga2Pt are only 3.3 at.% apart
OFFSETS = [(0, 11, "center"), (-8, -13, "right"), (-12, -3, "right"), (4, -14, "left"),
           (0, -14, "center"), (12, -3, "left"), (13, -7, "left"), (0, 11, "center")]


def figure(hull):
    x = hull["x_Pt"].to_numpy() * 100
    dft, model = hull["dEf_dft"].to_numpy(), hull["dEf_allegro"].to_numpy()
    resid = (model - dft) * 1000

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True,
                                 gridspec_kw=dict(height_ratios=[3, 1], hspace=0.1))
    ax.plot(x, dft, "--o", color="black", lw=1.5, ms=9, mfc="white", mew=1.5,
            label="DFT (PBE+D3)")
    ax.plot(x, model, "D", color="teal", ms=6, label=r"Allegro $r_{max}$=6, $\ell_{max}$=4")
    for xi, yi, label, (dx, dy, ha) in zip(x, dft, LABELS, OFFSETS):
        ax.annotate(label, (xi, yi), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="bottom" if dy > 0 else "top", fontsize=FS_TEXT)
    ax.set_ylabel(r"$\Delta E_\mathrm{f}$  (eV/atom)", fontsize=FS)
    ax.set_ylim(-0.75, 0.10)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.55, 0.95), fontsize=FS_TEXT)

    bx.axhline(0, color="black", lw=0.8, ls="--")
    bx.vlines(x, 0, resid, color="teal", lw=1.5, alpha=0.5)
    bx.plot(x, resid, "D", color="teal", ms=6)
    bx.set_ylabel("Allegro $-$ DFT\n(meV/atom)", fontsize=FS)
    bx.set_xlabel("Ga$_{100-x}$Pt$_x$", fontsize=FS)
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.tick_params(axis="both", labelsize=FS)
        for spine in a.spines.values():
            spine.set_color("black")
            spine.set_linewidth(0.9)
    bx.grid(color="0.88", lw=0.6)
    ax.grid(axis="x", color="0.88", lw=0.6)
    fig.canvas.draw()
    lo, hi = ax.get_ylim()
    for y in [t for t in ax.get_yticks() if lo <= t <= hi][::2]:   # every other grid line
        ax.axhline(y, color="0.88", lw=0.6, zorder=0)
    return fig


def text_numbers(hull):
    err = (hull["dEf_allegro"] - hull["dEf_dft"]) * 1000
    compounds = err.iloc[1:-1]
    print(f"MAE {compounds.abs().mean():.2f} meV/atom over the 6 compounds, "
          f"max |error| {err.abs().max():.2f} meV/atom")
    off = np.setdiff1d(np.arange(len(hull)), lower_hull(hull["x_Pt"], hull["dEf_dft"]))
    if len(off):
        print("WARNING: above the DFT hull:", ", ".join(hull["phase"].iloc[off]))
    else:
        print(f"All {len(hull)} phases lie on the DFT convex hull")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=config.DEFAULT_FIGURES_DIR / "si_fig2",
                   help="output folder")
    args = p.parse_args()
    hull = formation_energies(load_ev())
    fig = figure(hull)
    save(fig, Path(args.out) / "si_fig2", bbox_inches="tight")
    plt.close(fig)
    text_numbers(hull)


if __name__ == "__main__":
    main()
