"""
PTM crystalline fraction (FCC + HCP + BCC) per frame (trajectory -> CSV).

  data/crystalline_fraction/crystalline_fraction_{set}_{size}_{comp}_{label}_frames.csv

with columns ``frame, crystalline_fraction``; frames index the concatenated
trajectory that was read.

Paper runs:

  # Fig. 3a: full run (heating + hold + quench), every 100 ps
  python scripts/compute/crystalline_fraction.py --sets set2 set3 set4 --sizes 597 \
      --compositions Ga10Pt90 ... Ga90Pt10 Ga0Pt100 \
      --segments rampup ss rampdown --frame_step 100 --label full

  # Fig. 3c: quench at 20, 10 and 5 K/ns, every 10 ps
  python scripts/compute/crystalline_fraction.py --sets set2 --sizes 129 \
      --compositions Ga20Pt80 --quench_rate 20 --frame_step 10 --label quench20
  (same with --quench_rate 10 --label quench10 and --quench_rate 5 --label quench5)
"""

import argparse

import pandas as pd
from ovito.io import import_file

from gapt_scalms import data
from gapt_scalms.structure import crystalline_fraction
from gapt_scalms.systems import quench_trajectory_files, select_frames, trajectory_files


def run(set_id, size, composition, segments, quench_rate, frame_step, label):
    if quench_rate is not None:
        files = quench_trajectory_files(set_id, size, composition, quench_rate)
    else:
        files = trajectory_files(set_id, size, composition, segments)
    print(f"\n{set_id} | {size} atoms | {composition} | label {label}")
    for f in files:
        print(f"  {f}")
    pipeline = import_file(files)
    frames = select_frames(pipeline.source.num_frames, 0, None, frame_step)
    print(f"  {pipeline.source.num_frames} frames, sampling {len(frames)}")

    df = pd.DataFrame({"frame": frames,
                       "crystalline_fraction": [crystalline_fraction(pipeline, f)
                                                for f in frames]})
    out = data.frames_path("crystalline_fraction", set_id, size, composition, label)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"  Saved -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--sizes", nargs="+", type=int, required=True)
    p.add_argument("--compositions", nargs="+", required=True)
    p.add_argument("--segments", nargs="+", default=["rampup", "ss", "rampdown"],
                   choices=["rampup", "ss", "rampdown"])
    p.add_argument("--quench_rate", type=float, default=None,
                   help="read the quench run at this rate (K/ns) instead of --segments")
    p.add_argument("--frame_step", type=int, required=True)
    p.add_argument("--label", required=True)
    args = p.parse_args()
    for set_id in args.sets:
        for size in args.sizes:
            for composition in args.compositions:
                run(set_id, size, composition, args.segments, args.quench_rate,
                    args.frame_step, args.label)


if __name__ == "__main__":
    main()
