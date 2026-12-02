"""
Bulk Ga-Pt phases: energy vs volume and the convex hull, DFT vs Allegro.

Each of eight ordered phases is scanned over 21 isotropically scaled cells. The
energy of a phase is its lowest per-atom energy over the scan, and its
formation energy for Ga(1-x)Pt(x) is

    dEf(x) = Emin(x) - [(1 - x) Emin(Ga) + x Emin(Pt)]

computed separately for DFT and for the model, each against its own end members.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

PHASES = ["Ga", "Ga5Pt", "Ga7Pt3", "Ga2Pt", "GaPt", "GaPt2", "GaPt3", "Pt"]
METHODS = ("dft", "allegro")


def load_ev(data_dir=None):
    """One row per (phase, volume point), sorted by phase order and volume."""
    root = Path(data_dir) if data_dir is not None else config.data_dir()
    ev = pd.read_csv(root / "bulk_energies" / "bulk_energies_ev.csv")
    ev["phase"] = pd.Categorical(ev["phase"], PHASES, ordered=True)
    return ev.sort_values(["phase", "volume_per_atom"]).reset_index(drop=True)


def formation_energies(ev):
    """
    One row per phase: ``x_Pt``, ``Emin_{dft,allegro}`` and
    ``dEf_{dft,allegro}`` (eV/atom).
    """
    hull = ev.groupby("phase", observed=True).agg(
        x_Pt=("x_Pt", "first"),
        **{f"Emin_{m}": (f"E_{m}_per_atom", "min") for m in METHODS})
    for m in METHODS:
        e_ga, e_pt = hull.loc["Ga", f"Emin_{m}"], hull.loc["Pt", f"Emin_{m}"]
        hull[f"dEf_{m}"] = hull[f"Emin_{m}"] - ((1 - hull["x_Pt"]) * e_ga + hull["x_Pt"] * e_pt)
    return hull.reset_index()


def lower_hull(x, y):
    """Indices of the points on the lower convex envelope of (x, y)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    stack = []
    for i in np.argsort(x):
        while len(stack) >= 2:
            a, b = stack[-2], stack[-1]
            if (x[b] - x[a]) * (y[i] - y[a]) - (y[b] - y[a]) * (x[i] - x[a]) <= 0:
                stack.pop()
            else:
                break
        stack.append(i)
    return np.array(stack)
