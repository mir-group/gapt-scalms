"""
Coordination and neighbor-list stability of individual atoms.

Neighbors are all atoms (either species) within ``cutoff`` of the atom. The
neighbor stability between two frames is the Jaccard index of the two
neighbor-ID sets, |A & B| / |A | B|.
"""

import numpy as np
import pandas as pd
from ovito.data import CutoffNeighborFinder

from .systems import GA_TYPE, PT_TYPE

NEIGHBOR_CUTOFF = 3.5


def track_neighbors(pipeline, frames, atom_ids, cutoff=NEIGHBOR_CUTOFF):
    """
    Neighbors of the atoms *atom_ids* (particle identifiers) at each frame.

    Returns long-form ``frame, id, cn, n_Ga, n_Pt, neighbor_ids`` with
    ``neighbor_ids`` a sorted tuple of particle identifiers.
    """
    rows = []
    for frame in frames:
        data = pipeline.compute(frame)
        ids = np.asarray(data.particles["Particle Identifier"].array, dtype=int)
        types = np.asarray(data.particles["Particle Type"].array, dtype=int)
        finder = CutoffNeighborFinder(cutoff, data)
        for pid in atom_ids:
            index = int(np.flatnonzero(ids == pid)[0])
            neighbors = np.array([n.index for n in finder.find(index)], dtype=int)
            rows.append({
                "frame": frame,
                "id": pid,
                "cn": len(neighbors),
                "n_Ga": int((types[neighbors] == GA_TYPE).sum()),
                "n_Pt": int((types[neighbors] == PT_TYPE).sum()),
                "neighbor_ids": tuple(sorted(ids[neighbors].tolist())),
            })
    return pd.DataFrame(rows)


def load_tracked(path):
    """Read a neighbor_tracking CSV (neighbor IDs stored space-separated)."""
    df = pd.read_csv(path, keep_default_na=False)
    df["neighbor_ids"] = df["neighbor_ids"].map(_parse_ids)
    return df


def _parse_ids(text):
    """'4 5 104' -> (4, 5, 104); an atom with no neighbors is stored as ''."""
    return tuple(int(i) for i in text.split())


def jaccard(a, b):
    a, b = set(a), set(b)
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def neighbor_stability(tracked):
    """
    Jaccard index between the neighbor sets of consecutive frames, per atom.

    The value at frame i compares frames i and i+1; the last frame of each
    atom has no successor and is dropped.
    """
    rows = []
    for _, atom in tracked.sort_values("frame").groupby("id", sort=False):
        atom = atom.to_dict("records")
        for now, after in zip(atom[:-1], atom[1:]):
            rows.append({"frame": now["frame"], "id": now["id"], "cn": now["cn"],
                         "n_Ga": now["n_Ga"], "n_Pt": now["n_Pt"],
                         "jaccard": jaccard(now["neighbor_ids"], after["neighbor_ids"])})
    return pd.DataFrame(rows)
