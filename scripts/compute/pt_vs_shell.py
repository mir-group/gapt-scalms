"""
Shell-resolved Ga/Pt counts per frame (trajectory -> CSV).

For each sampled frame the NP is onion-peeled into concentric shells and the
Ga and Pt atoms in each shell are counted. Writes one long-form CSV per system,
one row per (frame, shell):

  data/pt_vs_shell/pt_vs_shell_{set}_{size}_{comp}_{label}_frames.csv

Paper (Fig. 2) runs, for every set, size and composition:

  # last 5 ns of the 773 K hold, every 10 ps   (Fig. 2a, 2b)
  python scripts/compute/pt_vs_shell.py --sets set2 set3 set4 --sizes 129 303 597 \
      --compositions Ga10Pt90 ... Ga90Pt10 \
      --segments ss --frame_start -5000 --frame_step 10 --label ss_last5ns

  # full heating ramp and full hold, every 10 ps   (Fig. 2c, 2d)
  python scripts/compute/pt_vs_shell.py ... --segments rampup --frame_step 10 --label rampup
  python scripts/compute/pt_vs_shell.py ... --segments ss     --frame_step 10 --label ss_full
"""

import argparse

import pandas as pd
from ovito.io import import_file

from gapt_scalms import data
from gapt_scalms.composition import FRAME_COLUMNS, shell_composition
from gapt_scalms.shells import ALPHA_RADIUS, peel_shells
from gapt_scalms.systems import get_size, select_frames, trajectory_files


def run(set_id, size, composition, segments, frame_start, frame_end, frame_step,
        label, radius):
    files = trajectory_files(set_id, size, composition, segments)
    print(f"\n{set_id} | {size} atoms | {composition} | {' + '.join(segments)}")
    for f in files:
        print(f"  {f}")

    pipeline = import_file(files)
    num_frames = pipeline.source.num_frames
    frames = select_frames(num_frames, frame_start, frame_end, frame_step)
    num_shells = get_size(size).num_shells
    print(f"  {num_frames} frames, sampling {len(frames)} "
          f"({frames[0]}..{frames[-1]} step {frame_step}), {num_shells} shells")

    rows = []
    for i, frame in enumerate(frames):
        if i % 100 == 0:
            print(f"    frame {frame} ({i + 1}/{len(frames)})", flush=True)
        comp = shell_composition(peel_shells(pipeline, frame, num_shells, radius))
        rows.append(comp.reset_index().assign(frame=frame))
    df = pd.concat(rows, ignore_index=True)[FRAME_COLUMNS]

    out = data.frames_path("pt_vs_shell", set_id, size, composition, label)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"  Saved -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--sizes", nargs="+", type=int, required=True)
    p.add_argument("--compositions", nargs="+", required=True)
    p.add_argument("--segments", nargs="+", default=["ss"],
                   choices=["rampup", "ss", "rampdown"])
    p.add_argument("--frame_start", type=int, default=0,
                   help="first frame; negative counts from the end")
    p.add_argument("--frame_end", type=int, default=None, help="last frame (inclusive)")
    p.add_argument("--frame_step", type=int, default=1)
    p.add_argument("--label", required=True,
                   help="name of the frame window in the output file, e.g. ss_last5ns")
    p.add_argument("--radius", type=float, default=ALPHA_RADIUS,
                   help="alpha-shape probe radius in Angstrom")
    args = p.parse_args()

    for set_id in args.sets:
        for size in args.sizes:
            for composition in args.compositions:
                run(set_id, size, composition, args.segments, args.frame_start,
                    args.frame_end, args.frame_step, args.label, args.radius)


if __name__ == "__main__":
    main()
