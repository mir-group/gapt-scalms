"""
Local crystalline order and partial radial distribution functions.

Crystalline fraction: polyhedral template matching (PTM, OVITO defaults: RMSD
cutoff 0.1, ICO and SC templates off); atoms matching FCC, HCP or BCC count as
crystalline, as a fraction of all atoms in the particle.

Core partial RDF: pair centres are the core atoms (left after peeling two
shells), neighbours are all atoms of the intact particle, so core atoms keep
their real environment. The histogram is divided by the shell volume only, i.e.
it is the shape of g(r), not normalised by density; curves are compared after
scaling each to its maximum. Near the particle surface the 6 A range reaches
vacuum, which damps the large-r peaks but not their positions.

Bulk partial RDF: OVITO's coordination analysis on the periodic cell.
"""

import numpy as np
from ovito.data import CutoffNeighborFinder
from ovito.modifiers import CoordinationAnalysisModifier, PolyhedralTemplateMatchingModifier

from .shells import peel_shells
from .systems import GA_TYPE, PT_TYPE

PTM = PolyhedralTemplateMatchingModifier
CRYSTALLINE_TYPES = (int(PTM.Type.FCC), int(PTM.Type.HCP), int(PTM.Type.BCC))
PTM_RMSD_CUTOFF = 0.1

RDF_CUTOFF = 6.0
RDF_BINS = 200
CORE_PEELS = 2      # core = atoms left after peeling surface and sub-surface
PAIRS = {"GaGa": (GA_TYPE, GA_TYPE), "PtPt": (PT_TYPE, PT_TYPE),
         "GaPt": (GA_TYPE, PT_TYPE), "total": (None, None)}


def ptm_modifier():
    ptm = PTM(rmsd_cutoff=PTM_RMSD_CUTOFF)
    ptm.structures[PTM.Type.ICO].enabled = False
    ptm.structures[PTM.Type.SC].enabled = False
    return ptm


def crystalline_fraction(pipeline, frame):
    """Fraction of all atoms classified FCC, HCP or BCC by PTM."""
    pipeline.modifiers.clear()
    pipeline.modifiers.append(ptm_modifier())
    structs = pipeline.compute(frame).particles["Structure Type"].array
    pipeline.modifiers.clear()
    return float(np.isin(structs, CRYSTALLINE_TYPES).sum()) / len(structs)


def core_ids(pipeline, frame, peels=CORE_PEELS):
    atoms = peel_shells(pipeline, frame, num_shells=peels + 1)
    return atoms.loc[atoms["shell"] == peels, "id"].to_numpy()


def core_prdf(pipeline, frame, cutoff=RDF_CUTOFF, bins=RDF_BINS, peels=CORE_PEELS):
    """Partial RDF shapes centred on the core atoms of one frame: (r, {pair: g})."""
    ids = core_ids(pipeline, frame, peels)
    data = pipeline.compute(frame)
    pids = data.particles["Particle Identifier"].array
    types = data.particles["Particle Type"].array
    centers = np.nonzero(np.isin(pids, ids))[0]
    pairs, vectors = CutoffNeighborFinder(cutoff, data).find_all(indices=centers)
    distance = np.linalg.norm(vectors, axis=1)
    center_type = types[pairs[:, 0]]
    neighbor_type = types[pairs[:, 1]]

    edges = np.linspace(0.0, cutoff, bins + 1)
    shell_volume = edges[1:] ** 3 - edges[:-1] ** 3    # constant factors cancel
    g = {}
    for key, (type_a, type_b) in PAIRS.items():
        if type_a is None:                               # total
            mask = np.ones(len(distance), dtype=bool)
        else:                                            # either atom may be the centre
            mask = (((center_type == type_a) & (neighbor_type == type_b))
                    | ((center_type == type_b) & (neighbor_type == type_a)))
        counts, _ = np.histogram(distance[mask], bins=edges)
        g[key] = counts / shell_volume
    r = 0.5 * (edges[:-1] + edges[1:])
    return r, g


def bulk_prdf(pipeline, frame, cutoff=RDF_CUTOFF, bins=RDF_BINS):
    """Partial and total g(r) of a periodic cell: (r, {pair: g})."""
    pipeline.modifiers.clear()
    pipeline.modifiers.append(CoordinationAnalysisModifier(cutoff=cutoff, number_of_bins=bins,
                                                           partial=True))
    table = pipeline.compute(frame).tables["coordination-rdf"]
    xy = table.xy()                       # columns: r, then one per pair "1-1", "1-2", ...
    names = list(table.y.component_names)
    g = {}
    for key, (type_a, type_b) in PAIRS.items():
        if type_a is not None:
            g[key] = xy[:, 1 + names.index(f"{type_a}-{type_b}")]

    pipeline.modifiers.clear()
    pipeline.modifiers.append(CoordinationAnalysisModifier(cutoff=cutoff, number_of_bins=bins,
                                                           partial=False))
    g["total"] = pipeline.compute(frame).tables["coordination-rdf"].xy()[:, 1]
    pipeline.modifiers.clear()
    return xy[:, 0], g
