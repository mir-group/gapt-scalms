"""
Simulated systems: sizes, compositions, replicates and trajectory files.

Atom types follow the LAMMPS convention used in all simulations:
type 1 = Ga, type 2 = Pt.
"""

import glob
import os
import re
from dataclasses import dataclass

from . import config

GA_TYPE = 1
PT_TYPE = 2

SETS = ("set2", "set3", "set4")

# Ga10Pt90 ... Ga90Pt10 in 10% steps
COMPOSITIONS = tuple(f"Ga{ga}Pt{100 - ga}" for ga in range(10, 100, 10))

# Segments of every run, in physical order: heating 300 -> 773 K,
# steady state at 773 K, quench 773 -> 300 K.
SEGMENTS = ("rampup", "ss", "rampdown")


@dataclass(frozen=True)
class Size:
    n_atoms: int
    diameter_nm: float   # radius-of-gyration diameter, see np-diameters analysis
    num_shells: int      # onion-peel shells, including the core
    files_per_segment: dict


SIZES = {
    129:  Size(129,  1.6, 3, {"rampup": 1, "ss": 1, "rampdown": 1}),
    303:  Size(303,  2.1, 4, {"rampup": 2, "ss": 2, "rampdown": 2}),
    597:  Size(597,  2.7, 5, {"rampup": 4, "ss": 3, "rampdown": 4}),
    1936: Size(1936, 3.8, 5, {"rampup": 0, "ss": 1, "rampdown": 1}),
}


def get_size(n_atoms):
    n_atoms = int(n_atoms)
    if n_atoms not in SIZES:
        raise ValueError(f"Unknown NP size {n_atoms}; expected one of {list(SIZES)}")
    return SIZES[n_atoms]


def parse_composition(composition):
    """'Ga30Pt70' -> (30, 70), nominal at.% of Ga and Pt."""
    m = re.fullmatch(r"Ga(\d+)Pt(\d+)", composition)
    if m is None:
        raise ValueError(f"Cannot parse composition '{composition}'")
    return int(m.group(1)), int(m.group(2))


def nominal_pt_percent(composition):
    return parse_composition(composition)[1]


def trajectory_files(set_id, size, composition, segments=("ss",), root=None):
    """
    Ordered list of trajectory files for one system.

    Segments are always returned in physical order (rampup, ss, rampdown),
    whatever order they are requested in. Layouts::

        129/303/597 atoms (one file per restart):
          {root}/{set}-{size}atoms/{comp}/{comp}_{size}_300-773K_rampup_{i}.all.bin
          {root}/{set}-{size}atoms/{comp}/{comp}_{size}_773K_ss_{i}.all.bin
          {root}/{set}-{size}atoms/{comp}/{comp}_{size}_773-300K_rampdown_{i}.all.bin

        same folder, one file per segment (used when present, e.g. Ga0Pt100):
          {root}/{set}-{size}atoms/{comp}/{set}_{comp}_{size}_{segment}_from_{step}.bin

        1936 atoms (ss and rampdown only):
          {root}/{set}-1936atoms/{set}_{comp}_1936_{segment}_consolidated.dump
    """
    for s in segments:
        if s not in SEGMENTS:
            raise ValueError(f"Unknown segment '{s}'; expected one of {SEGMENTS}")
    cfg = get_size(size)
    n = cfg.n_atoms
    if root is None:
        root = config.large_np_root() if n == 1936 else config.trajectory_root()

    if n == 1936:
        if "rampup" in segments:
            raise ValueError("No rampup segment exists for the 1936-atom NPs")
        folder = f"{root}/{set_id}-{n}atoms"
        segment_map = {
            s: [f"{folder}/{set_id}_{composition}_{n}_{s}_consolidated.dump"]
            for s in ("ss", "rampdown")
        }
    else:
        folder = f"{root}/{set_id}-{n}atoms/{composition}"
        segment_map = _consolidated_segment_map(folder, set_id, n, composition)
        if segment_map is None:
            stems = {
                "rampup": "300-773K_rampup",
                "ss": "773K_ss",
                "rampdown": "773-300K_rampdown",
            }
            segment_map = {
                s: [f"{folder}/{composition}_{n}_{stems[s]}_{i}.all.bin"
                    for i in range(1, cfg.files_per_segment[s] + 1)]
                for s in SEGMENTS
            }

    files = []
    for segment in SEGMENTS:
        if segment in segments:
            files += segment_map[segment]
    return files


# Ga-rich NPs whose diffusion onset lies near or below 300 K were re-run for
# the shell-resolved mobility analysis (Fig. 4) with heating from 50 K, not
# 300 K, at the same 20 K/ns.
LOW_T_HEATING_START = {"Ga90Pt10": 50.0, "Ga80Pt20": 50.0}


def heating_start_temperature(composition):
    """Starting temperature (K) of the heating run used for Fig. 4."""
    return LOW_T_HEATING_START.get(composition, 300.0)


def heating_trajectory_files(set_id, size, composition, root=None, low_t_root=None):
    """
    Trajectory of the heating run used for the mobility analysis.

    Runs heated from 50 K live in their own tree, one file per run::

        {low_t_root}/{comp}/set-{N}/{size}-atoms/{set}_{comp}_{size}_rampup_from_0.bin

    All others use the standard rampup segment followed by the hold, so that
    a window centred near 773 K can extend past the end of the ramp.
    """
    if composition in LOW_T_HEATING_START:
        low_t_root = config.low_t_heating_root() if low_t_root is None else low_t_root
        n = get_size(size).n_atoms
        set_n = set_id.removeprefix("set")
        return [f"{low_t_root}/{composition}/set-{set_n}/{n}-atoms/"
                f"{set_id}_{composition}_{n}_rampup_from_0.bin"]
    return trajectory_files(set_id, size, composition, ("rampup", "ss"), root)


# Quench-rate study (Fig. 3c): 129-atom Ga20Pt80, set2. The 10 and 5 K/ns
# quenches restart from the end of the set2 773 K hold; 20 K/ns is the
# production quench.
QUENCH_RATES_K_PER_NS = (20.0, 10.0, 5.0)


def quench_trajectory_files(set_id, size, composition, rate, root=None):
    """
    Quench (773 -> 300 K) at *rate* K/ns. Slower quenches are split in two
    restart files under kinetics/::

        {root}/kinetics/{set}-{size}atoms/{rate}K-ns/{comp}/{comp}_{size}_773-300K_{rate}K-ns_rampdown_{1,2}.all.bin
    """
    if rate == 20.0:
        return trajectory_files(set_id, size, composition, ("rampdown",), root)
    root = config.trajectory_root() if root is None else root
    n = get_size(size).n_atoms
    rate_name = f"{rate:g}K-ns"                     # e.g. "10K-ns"
    folder = f"{root}/kinetics/{set_id}-{n}atoms/{rate_name}/{composition}"
    return [f"{folder}/{composition}_{n}_773-300K_{rate_name}_rampdown_{i}.all.bin"
            for i in (1, 2)]


# Bulk references for the core RDFs (Fig. 3f): periodic cells of the ordered
# phases, relaxed with the MLFF and run under NPT at 300 K.
BULK_PHASES = ("gapt2", "ga3pt5")


def bulk_trajectory_file(phase, root=None):
    root = config.bulk_root() if root is None else root
    return f"{root}/{phase}/{phase}_equil_300K_from_0.all.bin"


def _consolidated_segment_map(folder, set_id, n_atoms, composition):
    """Segment -> [file] for the one-file-per-segment layout, or None if absent."""
    segment_map = {}
    for segment in SEGMENTS:
        pattern = os.path.join(
            folder, f"{set_id}_{composition}_{n_atoms}_{segment}_from_*.bin")
        matches = sorted(glob.glob(pattern))
        if len(matches) > 1:
            raise ValueError(f"Ambiguous trajectory for segment '{segment}': {matches}")
        segment_map[segment] = matches
    return segment_map if any(segment_map.values()) else None


def select_frames(num_frames, start=0, end=None, step=1):
    """
    Frame indices start..end (inclusive) every *step* frames.

    Negative *start*/*end* count from the end of the trajectory, so
    ``start=-5000`` selects the last 5000 frames.
    """
    start = start % num_frames if start < 0 else min(start, num_frames - 1)
    if end is None:
        end = num_frames - 1
    else:
        end = end % num_frames if end < 0 else min(end, num_frames - 1)
    if start > end:
        raise ValueError(f"start ({start}) > end ({end}) for {num_frames} frames")
    return list(range(start, end + 1, step))
