"""Shared test fixtures and paths.

Also puts the repo root on ``sys.path`` so the suite runs without an install.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAR_YIELDS = ROOT / "data" / "par_yields.csv"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
