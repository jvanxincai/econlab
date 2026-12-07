"""Runtime settings.

Two interpreters are involved and must never be confused:

* ``app venv``  – this package's own venv (FastAPI, pipeline, journal).
* ``analysis venv`` – a separate Python 3.11 environment holding
  pandas/pyfixest/statsmodels/rdrobust. Generated analysis scripts run there
  so that a broken numerics stack can never take down the web process.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
CONFIGS_DIR = PROJECT_ROOT / "configs"
FIXTURES_DIR = PROJECT_ROOT / "fx"
RUNS_ROOT = Path(os.environ.get("ECONLAB_RUNS", PROJECT_ROOT / "runs"))

SCHEMA_VERSION = "1.0"

#: interpreter used to execute generated analysis scripts
ANALYSIS_PYTHON = os.environ.get(
    "ECONLAB_ANALYSIS_PYTHON",
    str(PROJECT_ROOT / ".venv-analysis" / "Scripts" / "python.exe"),
)

#: hard limits shared by every stage
MAX_REPAIR_ROUNDS = 3
MAX_TABLE_WALL_SECONDS = 600
MAX_TABLE_TOKENS = 45_000


def runs_root() -> Path:
    """Return (and create) the directory holding all runs."""
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    return RUNS_ROOT


def analysis_python() -> str:
    """Return the configured analysis interpreter, validating that it exists."""
    p = Path(ANALYSIS_PYTHON)
    if not p.exists():
        raise FileNotFoundError(
            f"analysis interpreter not found: {p}. "
            "Create it with `python3.11 -m venv .venv-analysis` and install "
            "pandas/numpy/statsmodels/pyfixest/matplotlib."
        )
    return str(p)
