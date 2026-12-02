"""
Partial radial distribution functions of NP cores and bulk references
(trajectory -> CSV). Cutoff 6 A, 200 bins; mean and std over frames.

  data/prdf/prdf_core_{set}_{size}_{comp}_{label}.csv
  data/prdf/prdf_bulk_{phase}.csv

columns ``r, g_{total,GaGa,GaPt,PtPt}_{mean,std}``.

Paper (Fig. 3f), last 5 ns of the quench, every 10 ps, and the last 1500 ps
of the 300 K bulk runs, every 10 ps:

  python scripts/compute/prdf.py core --sets set4 --sizes 597 1936 --composition Ga40Pt60 \
      --frame_start -5000 --frame_step 10 --label rampdown_last5ns
  python scripts/compute/prdf.py bulk --phases gapt2 ga3pt5 --frame_start -1500 --frame_step 10
"""

import argparse

import numpy as np
import pandas as pd
from ovito.io import import_file

from gapt_scalms import config
from gapt_scalms.structure import PAIRS, bulk_prdf, core_prdf
from gapt_scalms.systems import bulk_trajectory_file, select_frames, trajectory_files


def average(pipeline, frames, prdf):
    acc = {key: [] for key in PAIRS}
    for i, f in enumerate(frames):
        if i % 100 == 0:
            print(f"    frame {f} ({i + 1}/{len(frames)})", flush=True)
        r, g = prdf(pipeline, f)
        for key in PAIRS:
            acc[key].append(g[key])
    out = {"r": r}
    for key in ("total", "GaGa", "GaPt", "PtPt"):
        stack = np.array(acc[key])
        out[f"g_{key}_mean"] = stack.mean(axis=0)
        out[f"g_{key}_std"] = stack.std(axis=0)
    return pd.DataFrame(out)


def save(df, name):
    out = config.data_dir() / "prdf" / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"  Saved -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="kind", required=True)
    c = sub.add_parser("core")
    c.add_argument("--sets", nargs="+", required=True)
    c.add_argument("--sizes", nargs="+", type=int, required=True)
    c.add_argument("--composition", required=True)
    c.add_argument("--segment", default="rampdown", choices=["rampup", "ss", "rampdown"])
    c.add_argument("--frame_start", type=int, default=-5000)
    c.add_argument("--frame_step", type=int, default=10)
    c.add_argument("--label", required=True)
    b = sub.add_parser("bulk")
    b.add_argument("--phases", nargs="+", required=True)
    b.add_argument("--frame_start", type=int, default=-1500)
    b.add_argument("--frame_step", type=int, default=10)
    args = p.parse_args()

    if args.kind == "core":
        for set_id in args.sets:
            for size in args.sizes:
                pipeline = import_file(trajectory_files(set_id, size, args.composition,
                                                        (args.segment,)))
                frames = select_frames(pipeline.source.num_frames, args.frame_start, None,
                                       args.frame_step)
                print(f"\ncore RDF | {set_id} | {size} atoms | {args.composition} | "
                      f"{len(frames)} frames ({frames[0]}..{frames[-1]})")
                save(average(pipeline, frames, core_prdf),
                     f"prdf_core_{set_id}_{size}_{args.composition}_{args.label}")
    else:
        for phase in args.phases:
            pipeline = import_file(bulk_trajectory_file(phase))
            frames = select_frames(pipeline.source.num_frames, args.frame_start, None,
                                   args.frame_step)
            print(f"\nbulk RDF | {phase} | {len(frames)} frames ({frames[0]}..{frames[-1]})")
            save(average(pipeline, frames, bulk_prdf), f"prdf_bulk_{phase}")


if __name__ == "__main__":
    main()
