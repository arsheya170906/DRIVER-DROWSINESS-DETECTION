"""Central configuration: paths and default hyper-parameters."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# MRL Eye Dataset location. Override with the MRL_DATASET_DIR environment variable.
DATASET_DIR = Path(os.environ.get("MRL_DATASET_DIR", ROOT / "data" / "mrl"))
PROCESSED_DIR = ROOT / "data" / "processed"
CACHE_FILE = PROCESSED_DIR / "mrl_64.npz"
SPLIT_FILE = PROCESSED_DIR / "splits.json"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
PROFILES_DIR = ROOT / "profiles"
LOGS_DIR = ROOT / "logs"
DB_PATH = Path(os.environ.get("DROWSY_DB", LOGS_DIR / "history.db"))   # override for tests

IMG_SIZE = 64          # eye crops are resized to IMG_SIZE x IMG_SIZE, grayscale
CLASS_NAMES = ("closed", "open")   # label 0 = closed, 1 = open (MRL convention)
SEED = 42

# Subject-independent split (37 MRL subjects)
N_VAL_SUBJECTS = 6
N_TEST_SUBJECTS = 6

# Generic (non-personalised) fallbacks, used when no calibration profile exists
DEFAULT_EAR_THRESHOLD = 0.21
DEFAULT_MAR_THRESHOLD = 0.60
