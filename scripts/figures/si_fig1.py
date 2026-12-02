"""
SI Figure 1 — energy vs volume of eight bulk Ga-Pt phases, DFT (PBE+D3) vs the
Allegro model (r_max = 6 A, l_max = 4), over 21 scaled cells each. Energies are
per atom, relative to the lowest DFT point of each phase, in meV/atom.

Also prints, per phase, the minimum energies and the largest DFT-Allegro
difference over the scan.

Input: data/bulk_energies/bulk_energies_ev.csv
Output: figures/si_fig1/si_fig1.{png,pdf,svg}
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator

from gapt_scalms import config
from gapt_scalms.bulk import PHASES, load_ev
from gapt_scalms.plotting import save

FS = 18


def tidy_xaxis(ax, nmax=2):
    """Ticks only at multiples of 0.5 A^3/atom, at most *nmax* of them."""
    lo, hi = ax.get_xlim()
    ticks = [x / 2 for x in range(math.ceil(lo * 2), math.floor(hi * 2) + 1)]
    if len(ticks) > nmax:
        ticks = [ticks[0], ticks[-1]] if nmax == 2 else [ticks[0], ticks[len(ticks) // 2], ticks[-1]]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))


def figure(ev):
    fig, axes = plt.subplots(1, len(PHASES), figsize=(20.5, 4.6))
    for ax, phase in zip(axes, PHASES):
        d = ev[ev["phase"] == phase]
        e0 = d["E_dft_per_atom"].min()
        ax.plot(d["volume_per_atom"], (d["E_dft_per_atom"] - e0) * 1000, color="black",
                marker="D", ms=3.5, lw=1.0, label="DFT")
        ax.plot(d["volume_per_atom"], (d["E_allegro_per_atom"] - e0) * 1000, color="teal",
                marker="o", ms=3.5, lw=1.0, alpha=0.9, label="Allegro r6/l4")
        tidy_xaxis(ax)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.tick_params(labelsize=FS)
    axes[0].set_ylabel(r"$E - E_\mathrm{min}^\mathrm{DFT}$ (meV/atom)", fontsize=FS)
    axes[0].legend(fontsize=11, frameon=False)
    fig.supxlabel(r"Volume ($\AA^3$/atom)", fontsize=FS, y=0.035)
    fig.subplots_adjust(left=0.066, right=0.995, bottom=0.20, top=0.97, wspace=0.45)
    return fig


def text_numbers(ev):
    print(f"{'phase':8s} {'V/atom min':>11s} {'DFT min':>12s} {'Allegro min':>12s} "
          f"{'max|diff| meV':>14s}")
    for phase in PHASES:
        d = ev[ev["phase"] == phase]
        diff = (d["E_dft_per_atom"] - d["E_allegro_per_atom"]).abs().max() * 1000
        print(f"{phase:8s} {d['volume_per_atom'].min():11.3f} {d['E_dft_per_atom'].min():12.6f} "
              f"{d['E_allegro_per_atom'].min():12.6f} {diff:14.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=config.DEFAULT_FIGURES_DIR / "si_fig1",
                   help="output folder")
    args = p.parse_args()
    ev = load_ev()
    fig = figure(ev)
    save(fig, Path(args.out) / "si_fig1")
    plt.close(fig)
    text_numbers(ev)


if __name__ == "__main__":
    main()
