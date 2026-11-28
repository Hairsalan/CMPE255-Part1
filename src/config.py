"""Central project configuration: file paths and global constants.

Every notebook imports from here so paths and random seeds are defined
in exactly one place.
"""
from pathlib import Path

# Project root = the folder that contains `src/`
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---- Data ----
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

AIRBNB_RAW = RAW_DIR / "airbnb" / "AB_NYC_2019.csv"
ENERGY_RAW = RAW_DIR / "energy" / "PJME_hourly.csv"

# ---- Outputs ----
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
AUTOVIML_DIR = REPORTS_DIR / "autoviml"   # AutoViML writes files to the working dir
MODELS_DIR = PROJECT_ROOT / "models"

# ---- Reproducibility ----
RANDOM_STATE = 42
TEST_SIZE = 0.20   # Airbnb random hold-out share (energy uses a chronological split)
