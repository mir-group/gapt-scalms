"""
Naming and loading of the cached analysis CSVs in ``data/``.

  data/{analysis}/{analysis}_{set}_{size}_{composition}_{label}_frames.csv
  data/{analysis}/{analysis}_{set}_{size}_{composition}_{label}.csv

*label* names the frame window the CSV covers, e.g. ``ss_last5ns``
(last 5 ns of the 773 K hold), ``ss_full`` or ``rampup``. ``*_frames.csv``
hold one row per sampled frame; the others are per-system tables.
"""

from pathlib import Path

import pandas as pd

from . import config


def frames_path(analysis, set_id, size, composition, label, data_dir=None):
    root = Path(data_dir) if data_dir is not None else config.data_dir()
    return root / analysis / f"{analysis}_{set_id}_{size}_{composition}_{label}_frames.csv"


def load_frames(analysis, set_id, size, composition, label, data_dir=None):
    return pd.read_csv(frames_path(analysis, set_id, size, composition, label, data_dir))


def table_path(analysis, set_id, size, composition, label, data_dir=None):
    root = Path(data_dir) if data_dir is not None else config.data_dir()
    return root / analysis / f"{analysis}_{set_id}_{size}_{composition}_{label}.csv"


def load_table(analysis, set_id, size, composition, label, data_dir=None):
    return pd.read_csv(table_path(analysis, set_id, size, composition, label, data_dir))
