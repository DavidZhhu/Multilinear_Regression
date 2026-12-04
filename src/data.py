"""Data loading helpers for the diamonds dataset."""
import hashlib

import pandas as pd

from src.config import (
    CV_FOLDS_CSV,
    CV_FOLDS_CSV_SHA256,
    FLAGGED_CSV,
    RAW_CSV,
    RAW_CSV_SHA256,
    SAMPLES_CSV,
    SAMPLES_CSV_SHA256,
)

CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]  # worst -> best
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
GRADE_ORDERS = {"cut": CUT_ORDER, "color": COLOR_ORDER, "clarity": CLARITY_ORDER}


def verify_raw_csv() -> None:
    """Raise if the raw CSV no longer matches the recorded download."""
    digest = hashlib.sha256(RAW_CSV.read_bytes()).hexdigest()
    if digest != RAW_CSV_SHA256:
        raise ValueError(
            f"{RAW_CSV} has SHA-256 {digest}, expected {RAW_CSV_SHA256}. "
            "The raw file must stay unchanged; restore it from the original download."
        )


def read_raw_csv() -> pd.DataFrame:
    """Read the checksum-verified raw CSV as stored, with the grades left as text.

    The file's unnamed row-number column becomes the index, so labels run 1 to 53,940, not from 0.
    """
    verify_raw_csv()
    return pd.read_csv(RAW_CSV, index_col=0)


def _cast_grades(df: pd.DataFrame) -> None:
    """Turn cut, color and clarity into ordered categoricals, worst grade first."""
    for column, order in GRADE_ORDERS.items():
        df[column] = pd.Categorical(df[column], categories=order, ordered=True)


def load_diamonds() -> pd.DataFrame:
    """Load the checksum-verified raw CSV with ordered categoricals."""
    df = read_raw_csv()
    _cast_grades(df)
    return df


def load_flagged() -> pd.DataFrame:
    """Load the cleaning step's output: every raw row with its quality flags and group id.

    Run ``venv/bin/python -m src.clean`` first. The file is compared with the cleaning rules run
    afresh on the verified raw data, so a stale or edited file is refused rather than used.

    It returns every raw row of all three samples. Until the model is locked, analysis code uses
    load_model_choice() instead (ANALYSIS_PLAN.md section 3).
    """
    from src.clean import add_flags  # imported here because src.clean imports this module

    if not FLAGGED_CSV.exists():
        raise FileNotFoundError(f"{FLAGGED_CSV} not found; run venv/bin/python -m src.clean first")
    df = pd.read_csv(FLAGGED_CSV, index_col="row_id")
    _cast_grades(df)
    if not df.equals(add_flags(load_diamonds())):
        raise ValueError(
            f"{FLAGGED_CSV} differs from the cleaning rules run on the raw data; "
            "rerun venv/bin/python -m src.clean"
        )
    return df


def _read_split_file(path, recorded_sha256) -> pd.DataFrame:
    if recorded_sha256 is None:
        raise ValueError(f"no SHA-256 recorded for {path.name} in src/config.py; run venv/bin/python -m src.split first")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; it is committed, so restore it from Git")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != recorded_sha256:
        raise ValueError(
            f"{path} has SHA-256 {digest}, expected {recorded_sha256}. The split is fixed once; "
            "restore the committed file rather than redrawing it."
        )
    return pd.read_csv(path, index_col="row_id")


def load_samples() -> pd.DataFrame:
    """The sample of every raw row (index row_id; columns group_id and sample), hash-checked.

    Samples: model_choice, significance and test (ANALYSIS_PLAN.md section 3). A stone's listings
    (one group_id) always share a sample; this is checked on every load.
    """
    samples = _read_split_file(SAMPLES_CSV, SAMPLES_CSV_SHA256)
    if (samples.groupby("group_id")["sample"].nunique() > 1).any():
        raise ValueError(f"{SAMPLES_CSV} puts one group in two samples")
    return samples


def load_model_choice(version: str | None = "main") -> pd.DataFrame:
    """The model-choice sample's flagged rows (see load_flagged), for exploring and choosing.

    ``version`` is a cleaning version from src/clean.py, applied to the whole flagged table before
    the sample's rows are taken; ``None`` keeps every raw model-choice row, flagged rows included,
    for inspecting them. There is deliberately no loader for the significance and test samples
    before the model is locked (guide sections 13 and 14).
    """
    from src.clean import keep_mask  # imported here because src.clean imports this module

    flagged = load_flagged()
    samples = load_samples()
    if not samples.index.equals(flagged.index) or not samples["group_id"].equals(flagged["group_id"]):
        raise ValueError(
            "the group ids from the current cleaning rules differ from the ones the split was drawn with. "
            "The split is never redrawn: restore the near-duplicate rule in src/clean.py that the split used, "
            "or record a deliberate change in DECISIONS.md and keep the split's group ids."
        )
    keep = keep_mask(flagged, version) if version is not None else pd.Series(True, index=flagged.index)
    return flagged[keep & (samples["sample"] == "model_choice")]


def load_cv_folds() -> pd.DataFrame:
    """Fold (0-4) of every raw model-choice row in each of ten CV repeats (columns repeat_0 to repeat_9).

    Take a cleaning version's rows with ``folds.loc[rows.index]``; a stone's listings always share a fold.
    """
    folds = _read_split_file(CV_FOLDS_CSV, CV_FOLDS_CSV_SHA256)
    samples = load_samples()
    model_choice = samples.index[samples["sample"] == "model_choice"]
    if not folds.index.equals(model_choice):
        raise ValueError(f"{CV_FOLDS_CSV} does not cover exactly the model-choice rows")
    repeats = [c for c in folds.columns if c.startswith("repeat_")]
    if any((folds.groupby("group_id")[c].nunique() > 1).any() for c in repeats):
        raise ValueError(f"{CV_FOLDS_CSV} puts one group in two folds")
    return folds


if __name__ == "__main__":
    print(load_diamonds().shape)
