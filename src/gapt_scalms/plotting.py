"""Shared plot style for the paper figures."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .systems import SIZES, parse_composition

# Embed PDF/PS text as TrueType so labels stay editable.
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

FS_LABEL = 18
FS_LEGEND = 16

COMPOSITION_COLORS = {
    "Ga10Pt90": "#1a3c6b",
    "Ga30Pt70": "#5b9bd5",
    "Ga50Pt50": "#dc143c",
    "Ga70Pt30": "#e65100",
    "Ga90Pt10": "#2ca02c",
}

SIZE_COLORS = {129: "#1a6b1a", 303: "#ff7f0e", 597: "#1f77b4"}
SIZE_MARKERS = {129: "s", 303: "^", 597: "o"}


# Shell colours for the mobility figures: surface red -> core blue, with
# intermediate stops so neighbouring shells differ in lightness as well as hue.
SURFACE_COLOR = "#c0392b"
CORE_COLOR = "#1f4e79"
_SHELL_STOPS = [SURFACE_COLOR, "#e07b54", "#9b8aa6", "#4a7fb5", CORE_COLOR]


def shell_colors(num_shells):
    cmap = LinearSegmentedColormap.from_list("surf_core", _SHELL_STOPS)
    return [cmap(x) for x in np.linspace(0, 1, num_shells)]


def composition_label(composition, upright=True):
    """
    'Ga30Pt70' -> Ga$_{30}$Pt$_{70}$. *upright* sets the whole label in math
    roman (Fig. 2); otherwise element symbols are text with math subscripts
    (Fig. 4).
    """
    ga, pt = parse_composition(composition)
    if upright:
        return r"$\mathrm{Ga_{%d}Pt_{%d}}$" % (ga, pt)
    return r"Ga$_{%d}$Pt$_{%d}$" % (ga, pt)


def size_label(n_atoms):
    """'597 – 2.7 nm'"""
    return f"{n_atoms} – {SIZES[int(n_atoms)].diameter_nm} nm"


def shell_label(shell):
    """0 -> Surface, 1 -> Sub-surface, 2 -> Core 1, 3 -> Core 2, ..."""
    return {0: "Surface", 1: "Sub-surface"}.get(shell, f"Core {shell - 1}")


def save(fig, path, formats=("png", "pdf", "svg"), dpi=300, **savefig_kwargs):
    """Save *fig* as path.png, path.pdf, ... (dpi only affects the PNG)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        out = path.with_suffix(f".{fmt}")
        fig.savefig(out, dpi=dpi, **savefig_kwargs)
        print(f"Saved -> {out}")
