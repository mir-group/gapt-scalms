"""
Surface ensemble statistics per frame (trajectory -> CSV).

For each sampled frame the surface monolayer is isolated and, per species,
its atoms are grouped into ensembles (cluster cutoff 3.5 A) and binned into
monomers, dimers, trimers and 4+-mers. One row per frame:

  data/surface_ensembles/surface_ensembles_{set}_{size}_{comp}_{label}_frames.csv

A non-default --cutoff is appended to the label (..._cut3.8), so sensitivity
runs never overwrite the production data.

Paper (Fig. 5a and the monolayer coverages in the text), last 5 ns of the
773 K hold, every 10 ps:

  python scripts/compute/surface_ensembles.py --sets set2 set3 set4 --sizes 129 303 597 \
      --compositions Ga10Pt90 ... Ga90Pt10 \
      --segments ss --frame_start -5000 --frame_step 10 --label ss_last5ns
"""

import argparse

from ovito.io import import_file

from gapt_scalms import data
from gapt_scalms.surface import CLUSTER_CUTOFF, surface_ensembles_over_frames
from gapt_scalms.systems import select_frames, trajectory_files


def run(set_id, size, composition, segments, frame_start, frame_end, frame_step,
        label, cutoff):
    files = trajectory_files(set_id, size, composition, segments)
    print(f"\n{set_id} | {size} atoms | {composition} | {' + '.join(segments)} "
          f"| cutoff {cutoff} A")
    pipeline = import_file(files)
    frames = select_frames(pipeline.source.num_frames, frame_start, frame_end, frame_step)
    print(f"  {pipeline.source.num_frames} frames, sampling {len(frames)} "
          f"({frames[0]}..{frames[-1]} step {frame_step})")

    df = surface_ensembles_over_frames(pipeline, frames, cutoff)
    if cutoff != CLUSTER_CUTOFF:
        label = f"{label}_cut{cutoff}"
    out = data.frames_path("surface_ensembles", set_id, size, composition, label)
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
    p.add_argument("--cutoff", type=float, default=CLUSTER_CUTOFF,
                   help="ensemble connectivity cutoff in Angstrom")
    args = p.parse_args()

    for set_id in args.sets:
        for size in args.sizes:
            for composition in args.compositions:
                run(set_id, size, composition, args.segments, args.frame_start,
                    args.frame_end, args.frame_step, args.label, args.cutoff)


if __name__ == "__main__":
    main()
