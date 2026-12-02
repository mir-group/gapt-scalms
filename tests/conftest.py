"""Make the figure scripts importable, so tests can check the numbers they plot."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "figures"))
