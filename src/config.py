"""Project paths and random seeds shared by every module (spec section 2.3)."""
from math import inf
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # original download; read-only, never edited
PROCESSED_DIR = DATA_DIR / "processed"  # written by the cleaning script; not committed
OUTPUTS_DIR = PROJECT_ROOT / "outputs"  # working tables and fitted objects; not committed
REPORTS_DIR = PROJECT_ROOT / "reports"  # generated reports that are committed

RAW_CSV = RAW_DIR / "diamonds.csv"
# SHA-256 of the file as downloaded from Kaggle on 2026-11-29 (see data/README.md).
RAW_CSV_SHA256 = "fc2f171cc18eae2138d01dcca7179db3bb30ff047dceae4467a056d52133810a"

# Written by `venv/bin/python -m src.clean` (guide section 4).
FLAGGED_CSV = PROCESSED_DIR / "diamonds_flagged.csv"
AUDIT_REPORT = REPORTS_DIR / "data_audit.md"

# Written once by `venv/bin/python -m src.split` (guide section 6) and committed: the sample of every
# raw row and the cross-validation folds inside the model-choice sample. The loaders in src/data.py
# refuse a file whose SHA-256 differs from the value recorded here when the files were first written.
SPLITS_DIR = DATA_DIR / "splits"
SAMPLES_CSV = SPLITS_DIR / "samples.csv"
CV_FOLDS_CSV = SPLITS_DIR / "cv_folds.csv"
SAMPLES_CSV_SHA256 = "7981411ded229c0187c8b99a33afd4a2e8c2162ac2ca4fe42897440e2dbb667f"
CV_FOLDS_CSV_SHA256 = "04138b0c006ae0c631b7747aebc0730a98fd2893356859cf324f7388def3c45d"
SPLIT_REPORT = REPORTS_DIR / "sample_split.md"

# Base seed for every split, CV repeat and bootstrap. Derive per-repeat seeds from it
# (e.g. RANDOM_SEED + repeat) and record any other seed in DECISIONS.md.
RANDOM_SEED = 42
CARAT_BANDS = (0.0, 1.0, 1.5, 2.0, 2.5, inf)

# Written by `venv/bin/python -m src.eda` (guide section 5). The report, its figures and the
# constants learned on the model-choice sample are committed; the working tables are not.
EDA_HYPOTHESES = REPORTS_DIR / "eda_hypotheses.md"  # the rules, fixed before the exploration ran
# SHA-256 of the rules as committed in f7c536d; src/eda.py refuses to run if they have changed.
EDA_HYPOTHESES_SHA256 = "9bdf13bf2369f24927c2d402aec07f72b740ba627eaade238f0457d7797f2615"
EDA_REPORT = REPORTS_DIR / "eda.md"
EDA_FIGURES = REPORTS_DIR / "figures" / "eda"
EDA_CONSTANTS = REPORTS_DIR / "model_choice_constants.json"
EDA_OUTPUTS = OUTPUTS_DIR / "eda"

CARAT_BASELINE_REPORT = REPORTS_DIR / "carat_baseline.md"
BENCHMARK_REPORT = REPORTS_DIR / "ols_benchmarks.md"
BENCHMARK_OUTPUTS = OUTPUTS_DIR / "benchmarks"
SELECTION_REPORT = REPORTS_DIR / "ols_selection.md"
SELECTION_SPECS = REPORTS_DIR / "ols_selection_specs.json"
SELECTION_OUTPUTS = OUTPUTS_DIR / "selection"
DIAGNOSTICS_REPORT = REPORTS_DIR / "ols_diagnostics.md"
DIAGNOSTICS_FIGURES = REPORTS_DIR / "figures" / "diagnostics"
DIAGNOSTICS_OUTPUTS = OUTPUTS_DIR / "diagnostics"
