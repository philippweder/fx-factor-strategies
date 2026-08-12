"""
Test configuration.

Redirects the package's data and figure directories into a temporary location
*before* the package is imported, because fx_factors.paths reads the
environment at import time. Without this the test suite would overwrite a real
data directory with simulated panels.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path

_TMP_ROOT = Path(tempfile.mkdtemp(prefix="fx-factors-tests-"))

os.environ["FX_FACTORS_DATA_DIR"] = str(_TMP_ROOT / "data")
os.environ["FX_FACTORS_FIGURES_DIR"] = str(_TMP_ROOT / "figures")
# Keep matplotlib's cache out of the user's home directory too.
os.environ.setdefault("MPLCONFIGDIR", str(_TMP_ROOT / "matplotlib"))

atexit.register(shutil.rmtree, _TMP_ROOT, ignore_errors=True)
