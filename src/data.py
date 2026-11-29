"""Data loading helpers for the diamonds dataset."""
import hashlib

import pandas as pd

from src.config import RAW_CSV, RAW_CSV_SHA256

CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]  # worst -> best
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]


def verify_raw_csv() -> None:
    """Raise if the raw CSV no longer matches the recorded download."""
    digest = hashlib.sha256(RAW_CSV.read_bytes()).hexdigest()
    if digest != RAW_CSV_SHA256:
        raise ValueError(
            f"{RAW_CSV} has SHA-256 {digest}, expected {RAW_CSV_SHA256}. "
            "The raw file must stay unchanged; restore it from the original download."
        )


def load_diamonds() -> pd.DataFrame:
    """Load the checksum-verified raw CSV with ordered categoricals.

    The file's unnamed row-number column becomes the index, so labels run 1 to 53,940, not from 0.
    """
    verify_raw_csv()
    df = pd.read_csv(RAW_CSV, index_col=0)
    df["cut"] = pd.Categorical(df["cut"], categories=CUT_ORDER, ordered=True)
    df["color"] = pd.Categorical(df["color"], categories=COLOR_ORDER, ordered=True)
    df["clarity"] = pd.Categorical(df["clarity"], categories=CLARITY_ORDER, ordered=True)
    return df


if __name__ == "__main__":
    print(load_diamonds().head())
