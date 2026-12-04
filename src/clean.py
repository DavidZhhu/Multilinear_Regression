"""Scripted cleaning step (guide section 4; ANALYSIS_PLAN.md section 2).

Adds a flag for every cleaning rule that needs no learned threshold, and a group id shared by
repeat listings of the same stone (near duplicates), then writes all 53,940 raw rows to
data/processed/. Nothing is deleted: a cleaning version picks rows from the flags when a
modelling sample is built, so every exclusion stays visible.

Extreme values need cut-offs learned on training rows only, so they are flagged after the split,
with fit_extreme_cutoffs() and flag_extremes().

Run ``venv/bin/python -m src.clean`` from the repo root. It stops before writing anything if a
count differs from PLANNED_COUNTS (the plan's counts) or an audit check fails; otherwise it writes
the processed file and the audit report (reports/data_audit.md).
"""
import hashlib
import math
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import AUDIT_REPORT, FLAGGED_CSV, PROJECT_ROOT, RAW_CSV, RAW_CSV_SHA256
from src.data import GRADE_ORDERS, load_diamonds, load_flagged, read_raw_csv

VARIABLES = ["carat", "cut", "color", "clarity", "depth", "table", "price", "x", "y", "z"]
NON_PRICE = [c for c in VARIABLES if c != "price"]

# Fixed thresholds from ANALYSIS_PLAN.md section 2; none is learned from the data.
DEPTH_ROUNDING = 1.0  # points between reported depth and 200·z/(x+y) allowed for rounding
DEPTH_CONTRADICTION = 10.0  # points beyond which the measurements contradict each other
XY_RANGE = (0.5, 2.0)
YZ_RANGE = (1.0, 3.0)

FLAG_RULES = {
    "nonpositive_price": "price ≤ 0",
    "zero_dimension": "x, y or z is 0 or less",
    "inconsistent_dimensions": (
        "x, y and z positive, and depth more than 10 points from 200·z/(x+y), "
        "or x/y outside 0.5–2, or y/z outside 1–3"
    ),
    "depth_mismatch": "x, y and z positive, and depth more than 1 and at most 10 points from 200·z/(x+y)",
    "exact_duplicate": "identical to another row in all ten columns, with x and y in either order",
    "near_duplicate": (
        "the same stone listed again: identical to another row in carat, color, clarity, depth, table, "
        "x, y and z, with x and y in either order; price and cut may differ"
    ),
}
FLAG_REASONS = {
    "nonpositive_price": "not a valid target",
    "zero_dimension": "physically impossible, and log(x·y·z) is undefined",
    "inconsistent_dimensions": "the measurements contradict each other",
    "depth_mismatch": "more than rounding, but possibly a genuine measurement difference",
    "exact_duplicate": "no listing id tells a repeat listing from a copied record",
    "near_duplicate": "repeat listings of one stone; each group stays together in every split",
}
FLAGS = list(FLAG_RULES)


@dataclass(frozen=True)
class CleaningVersion:
    """Which flagged rows a modelling sample leaves out."""

    description: str
    excluded_flags: tuple[str, ...]
    drop_extra_copies: bool = False  # keep only the lowest row_id of each exact-duplicate group


_MAIN_EXCLUSIONS = ("nonpositive_price", "zero_dimension", "inconsistent_dimensions")
CLEANING_VERSIONS = {
    "main": CleaningVersion("Main analysis", _MAIN_EXCLUSIONS),
    "impossible_only": CleaningVersion(
        "Sensitivity: keeps the inconsistent rows", ("nonpositive_price", "zero_dimension")
    ),
    "no_duplicate_copies": CleaningVersion(
        "Sensitivity: also drops the extra copies of exact duplicates", _MAIN_EXCLUSIONS, True
    ),
}

# The counts in ANALYSIS_PLAN.md sections 2 and 3, copied here: change both together. main() stops
# before writing anything if a fresh count differs, so a rule change that moves any count is caught.
PLANNED_COUNTS = {
    "raw rows": 53_940,
    "missing or unexpected values": 0,
    "nonpositive_price": 0,
    "zero_dimension": 20,
    "inconsistent_dimensions": 19,
    "depth_mismatch": 61,
    "exact_duplicate rows": 289,
    "exact_duplicate groups": 143,
    "near_duplicate rows": 20_940,
    "near_duplicate groups": 10_419,
    "main rows": 53_901,
    "main exact_duplicate rows": 287,
    "main exact_duplicate groups": 142,
    "main near_duplicate rows": 20_938,
    "main near_duplicate groups": 10_418,
    "impossible_only rows": 53_920,
    "no_duplicate_copies rows": 53_756,
}

# Published ranges from the guide's data dictionary (section 2.2).
PUBLISHED_RANGES = {
    "carat": (0.20, 5.01),
    "depth": (43, 79),
    "table": (43, 95),
    "price": (326, 18_823),
    "x": (0, 10.74),
    "y": (0, 58.9),
    "z": (0, 31.8),
}
EXPECTED_TYPES = {
    "carat": "float64",
    **{column: f"ordered category, {len(order)} levels" for column, order in GRADE_ORDERS.items()},
    "depth": "float64",
    "table": "float64",
    "price": "int64",
    "x": "float64",
    "y": "float64",
    "z": "float64",
}

# Extreme values (guide section 4.2): flagged after the split with cut-offs learned on training
# rows, kept, and examined in the influence analysis. Price is left out: an unusual price is
# judged against the predictors, through residuals and Cook's distance.
# Every screened column is the same for all listings of a stone, whichever girdle diameter was
# recorded as x: x and y enter only as their smaller and larger value (ANALYSIS_PLAN.md section 10).
EXTREME_COLUMNS = (
    "carat", "depth", "table", "xy_min", "xy_max", "z", "lw_ratio", "diameter_to_depth", "carat_to_estimate",
)
ROBUST_Z_LIMIT = 3.5  # Iglewicz and Hoaglin's modified z-score, 0.6745·(value − median)/MAD
MAD_SCALE = 0.6745
IQR_MULTIPLIER = 3.0  # Tukey's far-out fences
# Standard weight estimate for a round brilliant: carat ≈ 0.0061 · diameter² · depth in mm, so
# carat ÷ (0.0061·x·y·z) checks the recorded carat against the dimensions (guide section 7.2).
CARAT_PER_MM3 = 0.0061
# Cut-offs are rounded so that a recorded value lying exactly on one (say depth 56.9 when the
# quartiles are 61.1 and 62.5) is not flagged through binary rounding: only values beyond count.
CUTOFF_DECIMALS = 9


def add_flags(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the raw rows with the six flags and the near-duplicate group id added.

    ``group_id`` is the lowest row_id among a row's near duplicates and itself, so a row without
    a near duplicate is its own group.
    """
    if list(raw.columns) != VARIABLES:
        raise ValueError(f"expected columns {VARIABLES}, found {list(raw.columns)}")
    out = raw.rename_axis("row_id")
    positive = (out["x"] > 0) & (out["y"] > 0) & (out["z"] > 0)
    # Ratios only for rows whose x, y and z are all positive; the rest stay missing.
    x, y, z = (out[c].where(positive) for c in ("x", "y", "z"))
    depth_gap = (out["depth"] - 200 * z / (x + y)).abs()
    out["nonpositive_price"] = out["price"] <= 0
    out["zero_dimension"] = ~positive
    out["inconsistent_dimensions"] = positive & (
        (depth_gap > DEPTH_CONTRADICTION) | ~(x / y).between(*XY_RANGE) | ~(y / z).between(*YZ_RANGE)
    )
    out["depth_mismatch"] = positive & (depth_gap > DEPTH_ROUNDING) & (depth_gap <= DEPTH_CONTRADICTION)
    near_key = duplicate_key(out, exact=False)
    out["exact_duplicate"] = duplicate_key(out, exact=True).duplicated(keep=False)
    out["near_duplicate"] = near_key.duplicated(keep=False)
    row_ids = pd.Series(out.index, index=out.index)
    out["group_id"] = row_ids.groupby([near_key[c] for c in near_key.columns], observed=True).transform("min")
    return out


def duplicate_key(rows: pd.DataFrame, exact: bool) -> pd.DataFrame:
    """The columns that two duplicates share.

    Exact duplicates share all ten columns. Near duplicates are repeat listings of one stone: they
    share every measurement and the color and clarity grades, while price and the cut grade may
    differ, since sellers grade cut differently. In both, x and y may be swapped: they are two
    girdle diameters recorded in no fixed order.
    """
    columns = ["carat", "cut", "color", "clarity", "depth", "table", "z", "price"] if exact else [
        "carat", "color", "clarity", "depth", "table", "z"]
    key = rows[columns].copy()
    key["xy_min"] = rows[["x", "y"]].min(axis=1)
    key["xy_max"] = rows[["x", "y"]].max(axis=1)
    return key


def extra_copies(flagged: pd.DataFrame) -> pd.Series:
    """True for every exact duplicate except the lowest row_id of its group."""
    ordered = flagged.sort_index()
    return duplicate_key(ordered, exact=True).duplicated(keep="first").reindex(flagged.index)


def keep_mask(flagged: pd.DataFrame, version: str = "main") -> pd.Series:
    """True for the rows a cleaning version keeps.

    Apply it to the whole flagged table, then take each sample's rows from the result.
    """
    if version not in CLEANING_VERSIONS:
        raise ValueError(f"unknown cleaning version {version!r}; choose from {list(CLEANING_VERSIONS)}")
    spec = CLEANING_VERSIONS[version]
    keep = ~flagged[list(spec.excluded_flags)].any(axis=1)
    if spec.drop_extra_copies:
        keep &= ~extra_copies(flagged)
    return keep


def count_summary(flagged: pd.DataFrame) -> dict[str, int]:
    """The counts that PLANNED_COUNTS fixes, computed afresh."""
    counts = {
        "raw rows": len(flagged),
        # Grade labels outside the expected levels become missing when the grades are cast.
        "missing or unexpected values": int(flagged[VARIABLES].isna().sum().sum()),
    }
    for flag in FLAGS[:4]:
        counts[flag] = int(flagged[flag].sum())
    for prefix, rows in (("", flagged), ("main ", flagged[keep_mask(flagged, "main")])):
        for flag, exact in (("exact_duplicate", True), ("near_duplicate", False)):
            flagged_rows = rows[rows[flag]]
            counts[f"{prefix}{flag} rows"] = len(flagged_rows)
            counts[f"{prefix}{flag} groups"] = len(duplicate_key(flagged_rows, exact).drop_duplicates())
    for version in CLEANING_VERSIONS:
        counts[f"{version} rows"] = int(keep_mask(flagged, version).sum())
    return counts


def check_counts(flagged: pd.DataFrame) -> dict[str, int]:
    """Return the counts, or raise if any differs from PLANNED_COUNTS or the flags disagree."""
    counts = count_summary(flagged)
    count_problems = [
        f"{name}: found {counts.get(name)}, planned {planned}"
        for name, planned in PLANNED_COUNTS.items()
        if counts.get(name) != planned
    ]
    flag_problems = []
    if (flagged["exact_duplicate"] & ~flagged["near_duplicate"]).any():
        flag_problems.append("an exact duplicate is not flagged near_duplicate")
    group_sizes = flagged.groupby("group_id")["group_id"].transform("size")
    if not (flagged["near_duplicate"] == (group_sizes > 1)).all():
        flag_problems.append("near_duplicate disagrees with the group sizes")
    messages = []
    if count_problems:
        messages.append(
            "counts differ from PLANNED_COUNTS in src/clean.py, the copy of the counts in ANALYSIS_PLAN.md "
            "(if a rule changed on purpose, update both):\n  " + "\n  ".join(count_problems)
        )
    if flag_problems:
        messages.append("the flags contradict each other, a bug in add_flags():\n  " + "\n  ".join(flag_problems))
    if messages:
        raise ValueError("\n".join(messages))
    return counts


# ----------------------------------------------------------------------------------------------
# Extreme values: learned after the split, on training rows only (guide sections 4.3 and 6.4)


def extreme_inputs(rows: pd.DataFrame) -> pd.DataFrame:
    """The columns screened for extreme values: carat, depth, table, the smaller and larger girdle
    diameter, z, the length-to-width ratio max(x, y)/min(x, y), the mean diameter over z, and carat
    relative to the weight that x, y and z imply. None depends on which diameter was recorded as x."""
    if not (rows[["x", "y", "z"]] > 0).all().all():
        raise ValueError("extreme-value screening needs positive x, y and z; exclude zero_dimension rows")
    values = rows[["carat", "depth", "table", "z"]].copy()
    values["xy_min"] = np.minimum(rows["x"], rows["y"])
    values["xy_max"] = np.maximum(rows["x"], rows["y"])
    values["lw_ratio"] = values["xy_max"] / values["xy_min"]
    values["diameter_to_depth"] = (values["xy_min"] + values["xy_max"]) / (2 * rows["z"])
    # Built from the ordered diameters so that the floating-point result is the same bit for bit
    # whichever diameter was recorded as x.
    values["carat_to_estimate"] = rows["carat"] / (CARAT_PER_MM3 * values["xy_min"] * values["xy_max"] * rows["z"])
    return values[list(EXTREME_COLUMNS)]


def fit_extreme_cutoffs(train: pd.DataFrame) -> pd.DataFrame:
    """Learn robust z-score and IQR cut-offs on training rows only, one row per screened column."""
    values = extreme_inputs(train)
    median = values.median()
    mad = (values - median).abs().median()
    if (mad == 0).any():
        raise ValueError(f"MAD is zero for {list(mad.index[mad == 0])}; the robust z-score is undefined")
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    half_width = ROBUST_Z_LIMIT * mad / MAD_SCALE
    return pd.DataFrame(
        {
            "median": median,
            "mad": mad,
            "q1": q1,
            "q3": q3,
            "robust_z_low": (median - half_width).round(CUTOFF_DECIMALS),
            "robust_z_high": (median + half_width).round(CUTOFF_DECIMALS),
            "iqr_low": (q1 - IQR_MULTIPLIER * (q3 - q1)).round(CUTOFF_DECIMALS),
            "iqr_high": (q3 + IQR_MULTIPLIER * (q3 - q1)).round(CUTOFF_DECIMALS),
        }
    )


def flag_extremes(rows: pd.DataFrame, cutoffs: pd.DataFrame) -> pd.DataFrame:
    """Apply cut-offs learned by fit_extreme_cutoffs(), unchanged, to any rows."""
    if list(cutoffs.index) != list(EXTREME_COLUMNS):
        raise ValueError(f"cut-offs must cover {list(EXTREME_COLUMNS)} in that order")
    values = extreme_inputs(rows)
    flags = {}
    for column in EXTREME_COLUMNS:
        v, c = values[column], cutoffs.loc[column]
        flags[f"{column}_robust_z"] = (v < c["robust_z_low"]) | (v > c["robust_z_high"])
        flags[f"{column}_iqr"] = (v < c["iqr_low"]) | (v > c["iqr_high"])
    out = pd.DataFrame(flags, index=rows.index)
    out["extreme_any"] = out.any(axis=1)
    return out


# ----------------------------------------------------------------------------------------------
# Audit (guide sections 4.1 and 4.4)


def _type_name(series: pd.Series) -> str:
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return f"{'ordered ' if dtype.ordered else ''}category, {len(dtype.categories)} levels"
    return str(dtype)


def _unexpected_labels(raw_text: pd.DataFrame) -> dict[str, list[str]]:
    return {
        column: sorted(set(raw_text[column].dropna().unique()) - set(order))
        for column, order in GRADE_ORDERS.items()
    }


def audit_problems(raw_text: pd.DataFrame, flagged: pd.DataFrame) -> list[str]:
    """The guide's section 4.1 checks; each problem found needs investigating before modelling."""
    problems = []
    if list(raw_text.columns) != VARIABLES:
        problems.append(f"columns are {list(raw_text.columns)}, expected {VARIABLES}")
    for column, expected in EXPECTED_TYPES.items():
        if _type_name(flagged[column]) != expected:
            problems.append(f"{column} loads as {_type_name(flagged[column])}, expected {expected}")
    if raw_text.isna().any().any():
        problems.append("the raw file has missing values")
    for column, labels in _unexpected_labels(raw_text).items():
        if labels:
            problems.append(f"{column} has unexpected labels {labels}")
    for column, (low, high) in PUBLISHED_RANGES.items():
        found = (raw_text[column].min(), raw_text[column].max())
        if not (math.isclose(found[0], low) and math.isclose(found[1], high)):
            problems.append(f"{column} ranges over {found}, published {low}–{high}")
    return problems


def _fmt(value) -> str:
    """Thousands separators and at most two decimals."""
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    if isinstance(value, (float, np.floating)):
        text = f"{value:,.2f}"
        return text.rstrip("0").rstrip(".")
    return str(value)


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.2f}%"


def _table(headers: list[str], rows: list[list], align: str = "") -> list[str]:
    """A Markdown table; ``align`` holds one 'l' or 'r' per column (default left)."""
    rule = ["---:" if a == "r" else "---" for a in align.ljust(len(headers), "l")]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(rule) + "|"]
    lines += ["| " + " | ".join(_fmt(cell) for cell in row) + " |" for row in rows]
    return lines


def _row_ids(index: pd.Index, limit: int = 5) -> str:
    ids = [str(i) for i in index[:limit]]
    more = len(index) - limit
    return (", ".join(ids) + (f" and {more:,} more" if more > 0 else "")) if ids else "none"


def _depth_from_xyz(rows: pd.DataFrame) -> pd.Series:
    positive = (rows["x"] > 0) & (rows["y"] > 0) & (rows["z"] > 0)
    return (200 * rows["z"] / (rows["x"] + rows["y"])).where(positive)


def _failed_checks(row: pd.Series) -> str:
    """Which exclusion rule a row breaks, with the values that break it."""
    if row["zero_dimension"]:
        return ", ".join(f"{c} = {_fmt(row[c])}" for c in ("x", "y", "z") if row[c] <= 0)
    failed = []
    gap = abs(row["depth"] - 200 * row["z"] / (row["x"] + row["y"]))
    if gap > DEPTH_CONTRADICTION:
        failed.append(f"depth gap {_fmt(gap)}")
    for name, value, (low, high) in (
        ("x/y", row["x"] / row["y"], XY_RANGE),
        ("y/z", row["y"] / row["z"], YZ_RANGE),
    ):
        if not low <= value <= high:
            failed.append(f"{name} = {value:.3f}")
    return ", ".join(failed)


def audit_report(raw_text: pd.DataFrame, flagged: pd.DataFrame, counts: dict[str, int], processed_sha256: str) -> str:
    """The data audit as Markdown. Nothing in it relates price to another column."""
    n = len(flagged)
    loaded = flagged[VARIABLES]
    main = CLEANING_VERSIONS["main"]
    lines = [
        "# Data audit",
        "",
        "Generated by `venv/bin/python -m src.clean`; do not edit by hand. It covers the checks in "
        "the guide's sections 4.1 and 4.4 and the cleaning rules in "
        "[ANALYSIS_PLAN.md](../ANALYSIS_PLAN.md) section 2. Columns are summarised one at a time, beside "
        "consistency checks that compare predictors with each other (depth with the dimensions, x with y, "
        "carat with x·y·z). Nothing here relates price to another column.",
        "",
        f"Environment: Python {platform.python_version()}, pandas {pd.__version__}, NumPy {np.__version__}.",
        "",
        "## 1. Dataset",
        "",
    ]
    lines += _table(
        ["Item", "Value"],
        [
            ["File", f"`{RAW_CSV.relative_to(PROJECT_ROOT).as_posix()}`, SHA-256 `{RAW_CSV_SHA256}` (verified on load)"],
            ["Rows", f"{n:,} (expected 53,940)"],
            ["Columns", f"{len(VARIABLES)} variables (expected 10), plus an unnamed row-number column kept as `row_id`"],
            ["Column names", ", ".join(f"`{c}`" for c in VARIABLES)],
            ["Memory as loaded", f"{loaded.memory_usage(deep=True).sum() / 1e6:.2f} MB, grades as ordered categories"],
        ],
    )
    lines += ["", "First and last three rows:", ""]
    ends = pd.concat([loaded.head(3), loaded.tail(3)])
    lines += _table(["row_id"] + VARIABLES, [[str(i)] + list(r) for i, r in zip(ends.index, ends.itertuples(index=False))], "r" + "rlll" + "r" * 6)

    lines += ["", "## 2. Data types", ""]
    lines += _table(
        ["Column", "Expected", "As read", "As loaded"],
        [[c, EXPECTED_TYPES[c], str(raw_text[c].dtype), _type_name(loaded[c])] for c in VARIABLES],
    )
    lines += ["", "The grades are read as text and cast to ordered categories, worst grade first (guide Appendix A)."]

    lines += ["", "## 3. Missing values", ""]
    missing = raw_text.isna().sum()
    lines += _table(["Column", "Missing", "Percent"], [[c, int(missing[c]), _pct(int(missing[c]), n)] for c in VARIABLES], "lrr")

    lines += ["", "## 4. Category levels", ""]
    unexpected = _unexpected_labels(raw_text)
    for column, order in GRADE_ORDERS.items():
        freq = loaded[column].value_counts(sort=False)
        lines += [f"**{column}**, worst to best. Unexpected labels: {', '.join(unexpected[column]) or 'none'}.", ""]
        lines += _table(["Level", "Rows", "Percent"], [[level, int(freq[level]), _pct(int(freq[level]), n)] for level in order], "lrr")
        lines.append("")

    lines += ["## 5. Numeric ranges", ""]
    range_rows = []
    for column, (low, high) in PUBLISHED_RANGES.items():
        s = raw_text[column]
        q = s.quantile([0.01, 0.5, 0.99])
        matches = math.isclose(s.min(), low) and math.isclose(s.max(), high)
        range_rows.append([column, s.min(), q[0.01], q[0.5], q[0.99], s.max(), f"{_fmt(low)}–{_fmt(high)}", matches])
    lines += _table(["Column", "Min", "1%", "Median", "99%", "Max", "Published range", "Min and max match"], range_rows, "lrrrrrrl")
    lines += [
        "",
        "Published ranges are from the guide's data dictionary (section 2.2). They include the impossible "
        "zeros in x, y and z and the extreme y = 58.9 and z = 31.8, which the flags below catch.",
    ]

    lines += ["", "## 6. Quality flags", ""]
    flag_rows = []
    for flag in FLAGS:
        hits = flagged.index[flagged[flag]]
        action = "Excluded" if flag in main.excluded_flags else "Kept"
        flag_rows.append([f"`{flag}`", FLAG_RULES[flag], len(hits), _pct(len(hits), n), f"{action}: {FLAG_REASONS[flag]}", _row_ids(hits)])
    lines += _table(["Flag", "Rule", "Rows", "Percent", "Main analysis", "First row_ids"], flag_rows, "llrrll")

    excluded = flagged[~keep_mask(flagged, "main")].copy()
    lines += ["", f"### All {len(excluded)} rows excluded from the main analysis", ""]
    excluded_rows = []
    for row_id, row in excluded.iterrows():
        flag = next(f for f in main.excluded_flags if row[f])
        depth_calc = _depth_from_xyz(excluded.loc[[row_id]]).iloc[0]
        excluded_rows.append(
            [str(row_id), f"`{flag}`", row["carat"], row["depth"], row["x"], row["y"], row["z"],
             "—" if pd.isna(depth_calc) else depth_calc, _failed_checks(row)]
        )
    lines += _table(["row_id", "Flag", "carat", "depth", "x", "y", "z", "200·z/(x+y)", "Failed check"], excluded_rows, "rlrrrrrrl")

    mismatch = flagged[flagged["depth_mismatch"]]
    gaps = (mismatch["depth"] - _depth_from_xyz(mismatch)).abs()
    lines += [
        "",
        f"### Depth mismatches (kept): first 10 of {len(mismatch)}",
        "",
        f"Gaps between reported depth and 200·z/(x+y) run from {_fmt(gaps.min())} to {_fmt(gaps.max())} points "
        f"(median {_fmt(gaps.median())}).",
        "",
    ]
    lines += _table(
        ["row_id", "depth", "200·z/(x+y)", "Gap", "x", "y", "z"],
        [[str(i), r["depth"], 200 * r["z"] / (r["x"] + r["y"]), gaps[i], r["x"], r["y"], r["z"]] for i, r in mismatch.head(10).iterrows()],
        "rrrrrrr",
    )

    lines += ["", "## 7. Duplicates", ""]
    lines += [
        "Exact duplicates share all ten columns. Near duplicates are the same stone listed more than once: "
        "they share every measurement (carat, depth, table, x, y, z) and the color and clarity grades, while "
        "price and the cut grade may differ. In both, x and y may be swapped: they are two girdle diameters "
        f"recorded in no fixed order (x < y in {int((flagged['x'] < flagged['y']).sum()):,} raw rows, "
        f"x > y in {int((flagged['x'] > flagged['y']).sum()):,}).",
        "",
    ]
    dup_rows = []
    for label, flag in (("Exact duplicates", "exact_duplicate"), ("Near duplicates", "near_duplicate")):
        for scope, prefix in (("raw rows", ""), ("main modelling rows", "main ")):
            rows_n, groups_n = counts[f"{prefix}{flag} rows"], counts[f"{prefix}{flag} groups"]
            dup_rows.append([label, scope, rows_n, groups_n, rows_n - groups_n])
    lines += _table(["Kind", "Among", "Rows", "Groups", "Extra copies"], dup_rows, "llrrr")

    stored = flagged.duplicated(subset=NON_PRICE, keep=False)
    swap_key = duplicate_key(flagged, exact=True).drop(columns="price")
    swapped_ok = swap_key.duplicated(keep=False)
    build = [
        ["Nine columns other than price, x and y as stored", int(stored.sum()),
         len(flagged.loc[stored, NON_PRICE].drop_duplicates())],
        ["The same, with x and y in either order", int(swapped_ok.sum()), len(swap_key[swapped_ok].drop_duplicates())],
        ["The same, with the cut grade also free to differ (`near_duplicate`)", counts["near_duplicate rows"],
         counts["near_duplicate groups"]],
    ]
    stored_exact = int(flagged.duplicated(subset=VARIABLES, keep=False).sum())
    lines += ["", "How the near-duplicate rule was built up, on the raw rows:", ""]
    lines += _table(["Rows count as near duplicates when they share", "Rows", "Groups"], build, "lrr")
    lines += [
        "",
        f"Matching x and y as stored finds {stored_exact:,} exact duplicates, "
        + ("the same rows as in either order." if stored_exact == counts["exact_duplicate rows"]
           else f"against {counts['exact_duplicate rows']:,} in either order."),
    ]

    near = flagged[flagged["near_duplicate"]]
    by_group = near.groupby("group_id")
    cut_sets = by_group["cut"].agg(lambda s: " / ".join(g for g in GRADE_ORDERS["cut"] if g in set(s.astype(str))))
    mixed = cut_sets[by_group["cut"].nunique() > 1]
    lines += [
        "",
        f"In {len(mixed):,} near-duplicate groups the listings carry different cut grades, most often Very Good "
        "beside Premium or Good, which suggests sellers graded the same stone differently:",
        "",
    ]
    lines += _table(["Cut grades in the group", "Groups"], [[k, int(v)] for k, v in mixed.value_counts().items()], "lr")

    sizes = near["group_id"].value_counts().value_counts().sort_index()
    lines += ["", "Near-duplicate groups by size:", ""]
    lines += _table(["Rows in group", "Groups"], [[int(size), int(groups)] for size, groups in sizes.items()], "rr")
    split = int(keep_mask(flagged, "main").groupby(flagged["group_id"]).nunique().gt(1).sum())
    lines += [
        "",
        "Every exact duplicate is also a near duplicate. "
        + ("The main exclusions split no group: each is kept or excluded whole. " if split == 0
           else f"The main exclusions split {split} groups. ")
        + "Kept groups stay together in every sample and cross-validation fold (ANALYSIS_PLAN.md section 3).",
    ]

    exact = flagged[flagged["exact_duplicate"]]
    exact_key = duplicate_key(exact, exact=True)
    exact_rows = []
    for _, members in list(exact.groupby([exact_key[c] for c in exact_key.columns], observed=True, sort=False))[:3]:
        r = members.iloc[0]
        exact_rows.append([", ".join(str(i) for i in members.index)] + [r[c] for c in VARIABLES])
    lines += ["", "First three exact-duplicate groups:", ""]
    lines += _table(["row_ids"] + VARIABLES, exact_rows, "l" + "rlll" + "r" * 6)

    swap_only = (by_group["x"].nunique() > 1) & (by_group["cut"].nunique() == 1)
    cut_differs = by_group["cut"].nunique() > 1
    for title, chosen in (
        ("First three groups whose listings have x and y swapped, one line per row, without price:", swap_only),
        ("First three groups whose listings differ in cut grade, one line per row, without price:", cut_differs),
    ):
        ids = chosen.index[chosen][:3]
        example_rows = [[str(i), str(r["group_id"])] + [r[c] for c in NON_PRICE] for i, r in near[near["group_id"].isin(ids)].iterrows()]
        lines += ["", title, ""]
        lines += _table(["row_id", "group_id"] + NON_PRICE, example_rows, "rr" + "rlll" + "r" * 5)

    lines += ["", "## 8. Sample flow", ""]
    any_flag = flagged[FLAGS].any(axis=1)
    kept_flagged = any_flag & keep_mask(flagged, "main")
    flow = [
        ["Raw rows", n],
        ["Flagged rows (at least one flag)", int(any_flag.sum())],
        ["Excluded from the main analysis", n - counts["main rows"]],
    ]
    flow += [[f"– `{f}`", counts[f]] for f in main.excluded_flags]
    flow += [["Modelling rows (main analysis)", counts["main rows"]], ["– of which flagged and kept", int(kept_flagged.sum())]]
    lines += _table(["Step", "Rows"], flow, "lr")
    overlap = int(flagged[list(main.excluded_flags)].sum(axis=1).gt(1).sum())
    lines += [
        "",
        ("No row carries two exclusion flags, so their counts add up. " if overlap == 0
         else f"{overlap} rows carry more than one exclusion flag. ")
        + "The inconsistency checks apply only to rows whose x, y and z are all positive.",
        "",
        "Cleaning versions (`CLEANING_VERSIONS` in `src/clean.py`; ANALYSIS_PLAN.md section 2):",
        "",
    ]
    version_rows = []
    for name, spec in CLEANING_VERSIONS.items():
        excludes = ", ".join(f"`{f}`" for f in spec.excluded_flags)
        if spec.drop_extra_copies:
            excludes += ", and every exact duplicate after its group's lowest row_id"
        kept = counts[f"{name} rows"]
        version_rows.append([f"`{name}`", spec.description, excludes, n - kept, kept])
    lines += _table(["Version", "Use", "Excludes", "Rows excluded", "Rows kept"], version_rows, "lllrr")

    kept = flagged[keep_mask(flagged, "main")]
    weight_ratio = kept["carat"] / (CARAT_PER_MM3 * kept["x"] * kept["y"] * kept["z"])
    lines += [
        "",
        "## 9. Extreme values",
        "",
        "Not flagged here: their cut-offs must be learned on training rows only (guide sections 4.3 and 6.4). "
        "After the split, `fit_extreme_cutoffs()` learns them on the model-choice sample or a training fold, "
        "and `flag_extremes()` applies them unchanged to other rows. Screened columns: carat, depth, table, "
        "the smaller and larger of x and y, z, the length-to-width ratio max(x, y)/min(x, y), the mean "
        "diameter over z, (x + y)/(2z), and `carat_to_estimate`, the recorded carat divided by "
        f"{CARAT_PER_MM3}·x·y·z, the standard weight estimate for a round brilliant, which checks carat "
        f"against the dimensions (guide section 7.2). A value is flagged when its modified z-score, "
        f"{MAD_SCALE}·(value − median)/MAD, is beyond ±{_fmt(ROBUST_Z_LIMIT)}, or when it lies more than "
        f"{_fmt(IQR_MULTIPLIER)} × IQR beyond the quartiles. Flagged rows are kept and examined in the "
        "influence analysis.",
        "",
        f"`carat_to_estimate` across the main modelling rows has median {weight_ratio.median():.3f}. "
        "The eight lowest and five highest, which no exclusion rule catches (no price involved):",
        "",
    ]
    ends = pd.concat([weight_ratio.nsmallest(8), weight_ratio.nlargest(5)])
    lines += _table(
        ["row_id", "carat", "x", "y", "z", "carat_to_estimate"],
        [[str(i), kept.at[i, "carat"], kept.at[i, "x"], kept.at[i, "y"], kept.at[i, "z"], f"{v:.3f}"] for i, v in ends.items()],
        "rrrrrr",
    )
    lines += [
        "",
        "## 10. Output",
        "",
        f"`{FLAGGED_CSV.relative_to(PROJECT_ROOT).as_posix()}` (not committed): all {n:,} rows, with `row_id`, the ten "
        "variables, the six flags and `group_id`, the lowest row_id among a row's near duplicates and itself. "
        f"SHA-256 `{processed_sha256}`. `load_flagged()` in `src/data.py` reads it back and "
        "refuses it if it no longer matches the rules run on the raw data.",
        "",
    ]
    return "\n".join(lines)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    raw_text = read_raw_csv()
    flagged = add_flags(load_diamonds())
    counts = check_counts(flagged)  # raises before anything is written
    problems = audit_problems(raw_text, flagged)
    if problems:
        raise ValueError("the raw data fails the audit checks:\n  " + "\n  ".join(problems))

    FLAGGED_CSV.parent.mkdir(parents=True, exist_ok=True)
    flagged.to_csv(FLAGGED_CSV, lineterminator="\n")
    load_flagged()  # reads the file back and checks it against the rules
    processed_sha256 = _sha256(FLAGGED_CSV)
    AUDIT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_REPORT.write_text(audit_report(raw_text, flagged, counts, processed_sha256), encoding="utf-8", newline="\n")

    width = max(len(name) for name in counts)
    for name, value in counts.items():
        print(f"{name:<{width}}  {value:>7,}")
    print("\nAll counts match PLANNED_COUNTS (ANALYSIS_PLAN.md sections 2 and 3), and the audit checks pass.")
    print(f"Wrote {FLAGGED_CSV.relative_to(PROJECT_ROOT)} (SHA-256 {processed_sha256})")
    print(f"Wrote {AUDIT_REPORT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
