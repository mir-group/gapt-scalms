"""
Figure 5 — surface ensembles and surface Ga monomer dynamics.

  a  Monomer % of surface Pt and Ga ensembles vs composition, 303 atoms,
     last 5 ns of the 773 K hold. Each replicate is time-averaged, then
     mean and std across set2/3/4. Frames in which a
     species has no surface atoms have no defined monomer % and are skipped.
  c  Jaccard index between consecutive neighbor lists (1 ps apart) and
     coordination number of three surface Ga atoms (IDs 7, 114, 108) in the
     129-atom Ga10Pt90 NP, set2, frames 7000-8000 of the hold, shown as
     t = 0-1000 ps. Both curves are centred 10-frame (10 ps) rolling means.

Also prints the surface numbers quoted in the text (monomer % and single-site
Pt coverage in monolayers).

Input: data/surface_ensembles/*_ss_last5ns_frames.csv,
       data/neighbor_tracking/*_Ga10Pt90_ss_7to8ns_frames.csv
Output: figures/fig5/fig5{a,c}.{png,pdf,svg}
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gapt_scalms import config, data
from gapt_scalms.neighbors import load_tracked, neighbor_stability
from gapt_scalms.plotting import save
from gapt_scalms.surface import monomer_coverage_ml
from gapt_scalms.systems import COMPOSITIONS, SETS, nominal_pt_percent

SPECIES_COLOR = {"Pt": (0.663, 0.663, 0.663), "Ga": (0.000, 0.424, 0.396)}
TRACKED = {7: "hotpink", 114: "royalblue", 108: "crimson"}
ROLL = 10


def load_surface(size, composition):
    return [data.load_frames("surface_ensembles", s, size, composition, "ss_last5ns")
            for s in SETS]


def monomer_pct_vs_composition(size):
    rows = []
    for comp in COMPOSITIONS:
        reps = load_surface(size, comp)
        row = {"composition": comp, "pt_pct": nominal_pt_percent(comp)}
        for x in ("Pt", "Ga"):
            per_set = [f[f"{x}_monomer_pct"].mean() for f in reps]
            row[f"{x}_mean"] = np.mean(per_set)
            row[f"{x}_std"] = np.std(per_set, ddof=1)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("pt_pct").reset_index(drop=True)


def panel_a(size=303):
    df = monomer_pct_vs_composition(size)
    x, w = np.arange(len(df)), 0.35
    fig, ax = plt.subplots(figsize=(8, 4))
    for offset, sp in ((-w / 2, "Pt"), (w / 2, "Ga")):
        ax.bar(x + offset, df[f"{sp}_mean"], w, yerr=df[f"{sp}_std"], capsize=4,
               label=f"{sp} monomers", color=SPECIES_COLOR[sp], edgecolor=SPECIES_COLOR[sp])
    ax.set_xticks(x)
    ax.set_xticklabels(df["pt_pct"])
    ax.set_xlabel(r"$\mathrm{Ga}_{100-x}\mathrm{Pt}_{x}$", fontsize=14)
    ax.set_ylabel("Monomer %", fontsize=14)
    ax.set_ylim(0, 100)
    ax.tick_params(labelsize=14)
    ax.legend(fontsize=14, frameon=False)
    fig.tight_layout()
    return fig


def panel_c():
    tracked = load_tracked(data.frames_path("neighbor_tracking", "set2", 129, "Ga10Pt90",
                                            "ss_7to8ns"))
    stab = neighbor_stability(tracked)
    stab["time_ps"] = stab["frame"] - stab["frame"].min()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 4), sharex=True)
    for pid, color in TRACKED.items():
        s = stab[stab["id"] == pid].sort_values("frame")
        ax1.plot(s["time_ps"], s["jaccard"].rolling(ROLL, center=True).mean(),
                 color=color, linewidth=2)
        ax2.plot(s["time_ps"], s["cn"].rolling(ROLL, center=True).mean(),
                 color=color, linewidth=2)

    ax1.set_ylabel("Jaccard Index", fontsize=14)
    ax1.set_yticks([0.6, 0.8, 1.0])
    ax1.grid(True, axis="y", color="lightgray", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.set_ylim(0.45, 1.05)
    ax1.tick_params(axis="y", labelsize=14)

    ax2.set_ylabel("Coordination\nNumber", fontsize=14)
    ax2.set_xlabel("Time (ps)", fontsize=14)
    ax2.set_yticks([3, 5, 7, 9])
    ax2.grid(True, axis="y", color="lightgray", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.set_ylim(2.5, 9.5)
    ax2.set_xlim(0, 1000)
    ax2.tick_params(axis="both", labelsize=14)
    fig.tight_layout()
    return fig


def text_numbers(size=303):
    """Surface numbers quoted in the 'Catalytic Surface Evolution' section."""
    df = monomer_pct_vs_composition(size).set_index("composition")
    print(f"\nSurface Pt, {size} atoms, last 5 ns at 773 K (mean over set2/3/4):")
    for comp in ("Ga90Pt10", "Ga70Pt30"):
        ml = np.mean([monomer_coverage_ml(f, "Pt").mean() for f in load_surface(size, comp)])
        print(f"  {comp}: Pt monomer % = {df.loc[comp, 'Pt_mean']:.1f}, "
              f"single-site Pt coverage = {ml:.4f} ML")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=config.DEFAULT_FIGURES_DIR / "fig5",
                   help="output folder")
    args = p.parse_args()
    for name, make in (("fig5a", panel_a), ("fig5c", panel_c)):
        fig = make()
        save(fig, f"{args.out}/{name}")
        plt.close(fig)
    text_numbers()


if __name__ == "__main__":
    main()
