"""
Shell-resolved median squared displacement along the heating ramp
(trajectory -> CSV).

For every temperature of the ladder (25 K steps, plus 773 K) a 250 ps window
centred on that temperature is onion-peeled every 5 ps, and MedSD(lag) is
computed per shell for lags of 10-150 ps (see gapt_scalms.dynamics). One row
per (temperature, shell, lag):

  data/median_sd/median_sd_{set}_{size}_{comp}_heating.csv

Ga90Pt10 and Ga80Pt20 use the heating runs from 50 K (ladder 100-773 K), all
other compositions the standard runs from 300 K (ladder 325-773 K).

Paper (Fig. 4, SI Fig. 3):

  python scripts/compute/median_sd.py --sets set2 set3 set4 --sizes 303 597 \
      --compositions Ga90Pt10 Ga80Pt20 Ga70Pt30 Ga60Pt40
"""

import argparse

import pandas as pd
from ovito.io import import_file

from gapt_scalms import data
from gapt_scalms.dynamics import median_sd_at_temperature, temperature_ladder
from gapt_scalms.systems import get_size, heating_start_temperature, heating_trajectory_files


def run(set_id, size, composition, temperatures=None):
    files = heating_trajectory_files(set_id, size, composition)
    t_start = heating_start_temperature(composition)
    temperatures = temperature_ladder(t_start) if temperatures is None else temperatures
    print(f"\n{set_id} | {size} atoms | {composition} | heating from {t_start:.0f} K")
    for f in files:
        print(f"  {f}")

    pipeline = import_file(files)
    num_shells = get_size(size).num_shells
    tables = []
    for T in temperatures:
        print(f"  {T} K", flush=True)
        tables.append(median_sd_at_temperature(pipeline, T, t_start, num_shells))

    out = data.table_path("median_sd", set_id, size, composition, "heating")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(out, index=False)
    print(f"  Saved -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--sizes", nargs="+", type=int, required=True)
    p.add_argument("--compositions", nargs="+", required=True)
    p.add_argument("--temperatures", nargs="+", type=int, default=None,
                   help="subset of temperatures (default: the full ladder)")
    args = p.parse_args()
    for set_id in args.sets:
        for size in args.sizes:
            for composition in args.compositions:
                run(set_id, size, composition, args.temperatures)


if __name__ == "__main__":
    main()
