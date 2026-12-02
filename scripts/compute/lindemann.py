"""
Shell-resolved local Lindemann index along the heating ramp (trajectory -> CSV).

Same heating runs, temperature ladder and 250 ps windows as the median-SD
analysis (see gapt_scalms.lindemann). One row per (temperature, shell):

  data/lindemann/lindemann_{set}_{size}_{comp}_heating.csv

Paper (SI Fig. 4, Lindemann check of Fig. 4):

  python scripts/compute/lindemann.py --sets set2 set3 set4 --sizes 303 597 \
      --compositions Ga90Pt10 Ga80Pt20 Ga70Pt30 Ga60Pt40
"""

import argparse

import pandas as pd
from ovito.io import import_file

from gapt_scalms import data
from gapt_scalms.dynamics import temperature_ladder
from gapt_scalms.lindemann import lindemann_at_temperature
from gapt_scalms.systems import get_size, heating_start_temperature, heating_trajectory_files


def run(set_id, size, composition):
    files = heating_trajectory_files(set_id, size, composition)
    t_start = heating_start_temperature(composition)
    print(f"\n{set_id} | {size} atoms | {composition} | heating from {t_start:.0f} K")
    for f in files:
        print(f"  {f}")

    pipeline = import_file(files)
    num_shells = get_size(size).num_shells
    tables = []
    for T in temperature_ladder(t_start):
        print(f"  {T} K", flush=True)
        tables.append(lindemann_at_temperature(pipeline, T, t_start, num_shells))

    out = data.table_path("lindemann", set_id, size, composition, "heating")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(out, index=False)
    print(f"  Saved -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--sizes", nargs="+", type=int, required=True)
    p.add_argument("--compositions", nargs="+", required=True)
    args = p.parse_args()
    for set_id in args.sets:
        for size in args.sizes:
            for composition in args.compositions:
                run(set_id, size, composition)


if __name__ == "__main__":
    main()
