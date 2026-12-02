"""
Locations of trajectories and data.

Paths are read from a TOML file: ``$GAPT_SCALMS_CONFIG`` if set, otherwise
``config.toml`` at the repository root (see ``config.example.toml``).
"""

import os
import tomllib
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_FIGURES_DIR = REPO_ROOT / "figures"


@lru_cache(maxsize=1)
def _load():
    path = os.environ.get("GAPT_SCALMS_CONFIG", REPO_ROOT / "config.toml")
    path = Path(path)
    if not path.is_file():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f).get("paths", {})


def trajectory_root():
    """Root of all MD trajectories (layout in config.example.toml)."""
    return _required("trajectory_root")


# Sub-folders of trajectory_root. Each can be overridden by its own key in
# config.toml, for trajectories kept elsewhere.
_SUBFOLDERS = {
    "low_t_heating_root": "heating-from-50K",
    "large_np_root": "",
    "bulk_root": "bulk-300K",
}


def low_t_heating_root():
    """Heating runs started from 50 K (Ga90Pt10, Ga80Pt20)."""
    return _subfolder("low_t_heating_root")


def large_np_root():
    """1936-atom trajectories ({set}-1936atoms/...)."""
    return _subfolder("large_np_root")


def bulk_root():
    """Bulk reference runs ({phase}/{phase}_equil_300K_from_0.all.bin)."""
    return _subfolder("bulk_root")


def _subfolder(key):
    value = _load().get(key)
    return Path(value) if value is not None else trajectory_root() / _SUBFOLDERS[key]


def _required(key):
    value = _load().get(key)
    if value is None:
        raise RuntimeError(f"{key} is not configured. Set [paths].{key} in config.toml "
                           "(see config.example.toml).")
    return Path(value)


def has_path(key):
    """True if the trajectory folder *key* is configured and present on this machine."""
    try:
        path = _subfolder(key) if key in _SUBFOLDERS else _required(key)
    except RuntimeError:
        return False
    return path.is_dir()


def data_dir():
    return Path(_load().get("data_dir", DEFAULT_DATA_DIR))
