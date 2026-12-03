"""Project paths and random seeds shared by every module (spec section 2.3)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # original download; read-only, never edited
PROCESSED_DIR = DATA_DIR / "processed"  # written by the cleaning script; not committed
OUTPUTS_DIR = PROJECT_ROOT / "outputs"  # figures, tables, fitted objects; not committed
REPORTS_DIR = PROJECT_ROOT / "reports"  # generated reports that are committed

RAW_CSV = RAW_DIR / "diamonds.csv"
# SHA-256 of the file as downloaded from Kaggle on 2026-11-29 (see data/README.md).
RAW_CSV_SHA256 = "fc2f171cc18eae2138d01dcca7179db3bb30ff047dceae4467a056d52133810a"

# Written by `venv/bin/python -m src.clean` (guide section 4).
FLAGGED_CSV = PROCESSED_DIR / "diamonds_flagged.csv"
AUDIT_REPORT = REPORTS_DIR / "data_audit.md"

# Base seed for every split, CV repeat and bootstrap. Derive per-repeat seeds from it
# (e.g. RANDOM_SEED + repeat) and record any other seed in DECISIONS.md.
RANDOM_SEED = 42
