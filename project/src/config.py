"""Project-wide configuration values and filesystem helpers."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
RESULTS_DIR = PROJECT_ROOT / "results"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

DEFAULT_RANDOM_STATE = 42
DEFAULT_SAMPLE_SIZE = 600
DEFAULT_FEATURE_COUNT = 8
DEFAULT_MISSING_RATE = 0.15
DEFAULT_TARGET_COLUMN = "target"
DEFAULT_TEST_SIZE = 0.2
DEFAULT_CV_SPLITS = 5
DEFAULT_N_TRIALS = 10


def ensure_project_directories() -> None:
    """Create runtime directories used by the pipeline if they do not exist."""

    for directory in (DATA_DIR, NOTEBOOKS_DIR, RESULTS_DIR, FRONTEND_DIR):
        directory.mkdir(parents=True, exist_ok=True)
