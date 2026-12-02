"""
Same-species ensembles on the nanoparticle surface.

The surface (shell 0 of the onion peel) is isolated, and for each species the
surface atoms are grouped into connected clusters ("ensembles"): two atoms
closer than ``cutoff`` belong to the same ensemble. Ensembles are binned into
monomers, dimers, trimers and 4+-mers.

The cutoff is 3.5 A for both species and every composition: it lies in the
first-minimum region of both the Ga-Ga and Pt-Pt partial RDFs. It is kept
fixed so that the monomer % vs. composition trend is not mixed with a changing
measurement definition.

Two normalisations of the monomer abundance:

  X_monomer_pct       monomers / (all X ensembles) x 100   (Fig. 5a)
  X_monomer_atom_pct  monomers / (all surface X atoms) x 100

Past percolation the first is misleading: once X covers most of the surface it
forms a few large ensembles and the denominator is tiny. Site densities quoted
in monolayers use :func:`monomer_coverage_ml`.
"""

import numpy as np
import pandas as pd
from ovito.modifiers import ClusterAnalysisModifier, ExpressionSelectionModifier

from .shells import keep_surface_only
from .systems import GA_TYPE, PT_TYPE

CLUSTER_CUTOFF = 3.5
SPECIES = {"Ga": GA_TYPE, "Pt": PT_TYPE}


def ensemble_counts(cluster_sizes):
    """Monomers, dimers, trimers and 4+-mers among the ensembles of one species."""
    sizes = np.asarray(cluster_sizes, dtype=int)
    return {
        "n_atoms": int(sizes.sum()),
        "n_clusters": len(sizes),
        "monomers": int((sizes == 1).sum()),
        "dimers": int((sizes == 2).sum()),
        "trimers": int((sizes == 3).sum()),
        "four_plus": int((sizes >= 4).sum()),
    }


def _percent(part, whole, digits=3):
    return round(100.0 * part / whole, digits) if whole else float("nan")


def species_columns(x, counts, n_surface):
    """The CSV columns of species *x* (Ga or Pt) for one frame."""
    n_clusters = counts["n_clusters"]
    return {
        f"n_{x}_surface": counts["n_atoms"],
        f"{x}_coverage": round(counts["n_atoms"] / n_surface, 4) if n_surface else float("nan"),
        f"{x}_n_clusters": n_clusters,
        f"{x}_monomers": counts["monomers"],
        f"{x}_dimers": counts["dimers"],
        f"{x}_trimers": counts["trimers"],
        f"{x}_four_plus": counts["four_plus"],
        f"{x}_monomer_pct": _percent(counts["monomers"], n_clusters),
        f"{x}_dimer_pct": _percent(counts["dimers"], n_clusters),
        f"{x}_trimer_pct": _percent(counts["trimers"], n_clusters),
        f"{x}_four_plus_pct": _percent(counts["four_plus"], n_clusters),
        f"{x}_monomer_atom_pct": _percent(counts["monomers"], counts["n_atoms"]),
    }


def surface_ensembles(pipeline, frame, cutoff=CLUSTER_CUTOFF):
    """
    Ensemble statistics of one frame, as one CSV row. *pipeline* must already
    have the surface-only stack (:func:`gapt_scalms.shells.keep_surface_only`).
    """
    n_base = len(pipeline.modifiers)
    counts = {}
    for x, atom_type in SPECIES.items():
        pipeline.modifiers.append(
            ExpressionSelectionModifier(expression=f"ParticleType == {atom_type}"))
        pipeline.modifiers.append(
            ClusterAnalysisModifier(cutoff=cutoff, only_selected=True, sort_by_size=True))
        data = pipeline.compute(frame)
        n_surface = int(data.particles.count)
        counts[x] = ensemble_counts(data.tables["clusters"]["Cluster Size"])
        # remove the species selection again, keeping the surface-only stack
        while len(pipeline.modifiers) > n_base:
            del pipeline.modifiers[-1]

    row = {"frame": int(frame), "n_surface_atoms": n_surface}
    for x in SPECIES:
        row.update(species_columns(x, counts[x], n_surface))
    return row


def surface_ensembles_over_frames(pipeline, frames, cutoff=CLUSTER_CUTOFF):
    keep_surface_only(pipeline)
    rows = []
    for i, frame in enumerate(frames):
        if i % 100 == 0:
            print(f"    frame {frame} ({i + 1}/{len(frames)})", flush=True)
        rows.append(surface_ensembles(pipeline, frame, cutoff))
    pipeline.modifiers.clear()
    return pd.DataFrame(rows)


def monomer_coverage_ml(frames, species):
    """
    Per-frame coverage of *species* monomers in monolayers: isolated surface
    atoms of that species divided by all surface atoms.
    """
    return frames[f"{species}_monomers"] / frames["n_surface_atoms"]
