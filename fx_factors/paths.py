"""
paths.py
--------
Filesystem locations shared by every module in the package.

Both directories resolve relative to the project root, so the pipeline works
from any working directory. Each can be redirected with an environment
variable, which is how the test suite keeps its generated panels out of a real
data directory:

    FX_FACTORS_DATA_DIR      where input and intermediate tables are read/written
    FX_FACTORS_FIGURES_DIR   where PDF figures are written

The variables are read at import time, so set them before importing the
package.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve(env_var: str, default: Path) -> Path:
    """Return the override from `env_var` if set, otherwise `default`."""
    override = os.environ.get(env_var)
    if override:
        return Path(override).expanduser().resolve()
    return default


DATA_DIR = _resolve("FX_FACTORS_DATA_DIR", PROJECT_ROOT / "data")
FIGURES_DIR = _resolve("FX_FACTORS_FIGURES_DIR", PROJECT_ROOT / "figures")
