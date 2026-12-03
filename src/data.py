"""Data loading helpers for the diamonds dataset."""
import hashlib

import pandas as pd

from src.config import FLAGGED_CSV, RAW_CSV, RAW_CSV_SHA256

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


if __name__ == "__main__":
    print(load_diamonds().shape)
