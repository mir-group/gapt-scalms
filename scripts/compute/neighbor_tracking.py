"""
Coordination and neighbor IDs of selected atoms, every frame (trajectory -> CSV).

Neighbors are all atoms within 3.5 A. One row per (frame, atom):

  data/neighbor_tracking/neighbor_tracking_{set}_{size}_{comp}_{label}_frames.csv

Paper (Fig. 5c): three surface Ga monomers of the 129-atom Ga10Pt90 NP (set2),
chosen by inspection of the trajectory, over 1 ns of the 773 K hold
(frames 7000-8000 of the ss segment, 1 ps apart):

  python scripts/compute/neighbor_tracking.py --set set2 --size 129 \
      --composition Ga10Pt90 --segment ss --atoms 7 114 108 \
      --frame_start 7000 --frame_end 8000 --label ss_7to8ns
"""

import argparse

from ovito.io import import_file

from gapt_scalms import data
from gapt_scalms.neighbors import NEIGHBOR_CUTOFF, track_neighbors
from gapt_scalms.systems import select_frames, trajectory_files


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--composition", required=True)
    p.add_argument("--segment", default="ss", choices=["rampup", "ss", "rampdown"])
    p.add_argument("--atoms", nargs="+", type=int, required=True,
                   help="particle identifiers to track")
    p.add_argument("--frame_start", type=int, default=0)
    p.add_argument("--frame_end", type=int, default=None)
    p.add_argument("--frame_step", type=int, default=1)
    p.add_argument("--label", required=True)
    p.add_argument("--cutoff", type=float, default=NEIGHBOR_CUTOFF)
    args = p.parse_args()

    pipeline = import_file(trajectory_files(args.set, args.size, args.composition,
                                            (args.segment,)))
    frames = select_frames(pipeline.source.num_frames, args.frame_start, args.frame_end,
                           args.frame_step)
    print(f"Tracking atoms {args.atoms} over {len(frames)} frames "
          f"({frames[0]}..{frames[-1]}), cutoff {args.cutoff} A")
    df = track_neighbors(pipeline, frames, args.atoms, args.cutoff)
    df["neighbor_ids"] = [" ".join(map(str, n)) for n in df["neighbor_ids"]]

    out = data.frames_path("neighbor_tracking", args.set, args.size, args.composition,
                           args.label)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
