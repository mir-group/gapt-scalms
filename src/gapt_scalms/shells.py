"""
Concentric shell assignment by onion-peeling.

The outer surface is identified with OVITO's alpha-shape surface mesh, those
atoms are assigned to shell 0 and removed, and the procedure is repeated on
the remaining interior. After ``num_shells - 1`` peels, the atoms left over
form the core (shell ``num_shells - 1``).

  shell 0 = surface, shell 1 = sub-surface, shells 2.. = core layers
"""

import numpy as np
import pandas as pd
from ovito.modifiers import (ConstructSurfaceModifier, DeleteSelectedModifier,
                             InvertSelectionModifier)

ALPHA_RADIUS = 2.8      # probe-sphere radius (Angstrom)
SMOOTHING_LEVEL = 3


def surface_modifier(radius=ALPHA_RADIUS, smoothing_level=SMOOTHING_LEVEL):
    """Alpha-shape surface mesh that selects the surface atoms."""
    return ConstructSurfaceModifier(
        method=ConstructSurfaceModifier.Method.AlphaShape,
        radius=radius,
        smoothing_level=smoothing_level,
        select_surface_particles=True,
    )


def keep_surface_only(pipeline, radius=ALPHA_RADIUS, smoothing_level=SMOOTHING_LEVEL):
    """
    Replace the modifier stack of *pipeline* so its output holds only the
    surface atoms (shell 0), with their original positions.
    """
    pipeline.modifiers.clear()
    pipeline.modifiers.append(surface_modifier(radius, smoothing_level))
    pipeline.modifiers.append(InvertSelectionModifier())
    pipeline.modifiers.append(DeleteSelectedModifier())


def peel_shells(pipeline, frame, num_shells, radius=ALPHA_RADIUS,
                smoothing_level=SMOOTHING_LEVEL, positions=False):
    """
    Assign every atom of *frame* to a shell.

    The modifier stack of *pipeline* is cleared before and after.

    Returns
    -------
    pandas.DataFrame
        One row per atom, columns ``id``, ``shell``, ``type``, plus ``x``,
        ``y``, ``z`` if *positions* is True.
    """
    if num_shells < 2:
        raise ValueError("num_shells must be >= 2 (surface + core)")

    surface = surface_modifier(radius, smoothing_level)
    pipeline.modifiers.clear()

    shells = []
    for shell in range(num_shells - 1):
        # Find the surface of what is left, record it, then delete it.
        pipeline.modifiers.append(surface)
        atoms = _atom_table(pipeline.compute(frame), positions)
        on_surface = atoms["selected"]
        shells.append(atoms[on_surface].assign(shell=shell))
        pipeline.modifiers.append(DeleteSelectedModifier())

    # The atoms the last peel did not select form the core.
    shells.append(atoms[~on_surface].assign(shell=num_shells - 1))
    pipeline.modifiers.clear()

    columns = ["id", "shell", "type"] + (["x", "y", "z"] if positions else [])
    return pd.concat(shells, ignore_index=True)[columns]


def _atom_table(data, positions):
    """Particle id, type, surface selection (and positions) of one computed frame."""
    table = pd.DataFrame({
        "id": np.asarray(data.particles["Particle Identifier"].array, dtype=int),
        "type": np.asarray(data.particles["Particle Type"].array, dtype=int),
        "selected": np.asarray(data.particles["Selection"].array) == 1,
    })
    if positions:
        xyz = np.array(data.particles.positions.array)
        table["x"], table["y"], table["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    return table
