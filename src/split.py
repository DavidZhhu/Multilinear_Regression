"""Sample split and cross-validation folds (guide section 6; ANALYSIS_PLAN.md sections 3 and 10).

Every raw row is assigned once, before any exploration, to one of three samples: model choice
(35%), significance (35%) or test (30%). The units are the near-duplicate groups of src/clean.py
(``group_id``), which stand in for stones: the 10,419 groups of repeat listings and every row listed
once, 43,419 units in all. No stone's repeat listings sit on both sides of a split. Inside the model-choice sample the same allocator fixes five folds for each of ten CV repeats.

How the allocator works:

1. Price bands. Groups are ordered by the mean log price of their rows, ties by group_id, and cut
   into ten bands of about equal row counts. With the N rows numbered 0 to N-1 in this order, a
   group that starts at row s and has n rows joins band floor(10(2s + n) / (2N)), the band holding
   the midpoint of its rows (for an even n, its upper middle row). The bands are used for splitting
   only; they are not saved and never enter a model.
2. Order. Within a band, groups are ordered by the SHA-256 of "<salt>|<group_id>", with the salt
   "samples|42" for the samples and "folds|42|<repeat>" for the folds (42 is RANDOM_SEED). No
   random-number library is involved, so the order cannot change with a library version.
3. Cuts. Walking that order, the band is cut at the group boundaries nearest to 35% and 70% of its
   rows (folds: 20%, 40%, 60% and 80%), the lower boundary on a tie. A group holds at most five
   rows, so in every band each share is within five rows of its target.

Run ``venv/bin/python -m src.split`` from the repo root. The first run writes data/splits/; later
runs recompute the split and stop if it differs from the files, which are never overwritten. Every
run checks the split and rewrites reports/sample_split.md. The files' SHA-256 values are recorded
in src/config.py, and the loaders in src/data.py refuse files that do not match them.
"""
import hashlib
import platform

import numpy as np
import pandas as pd

from src.clean import keep_mask
from src.config import (
    CV_FOLDS_CSV,
    CV_FOLDS_CSV_SHA256,
    PROJECT_ROOT,
    RANDOM_SEED,
    SAMPLES_CSV,
    SAMPLES_CSV_SHA256,
    SPLIT_REPORT,
)
from src.data import GRADE_ORDERS, load_flagged

SAMPLE_SHARES = {"model_choice": 35, "significance": 35, "test": 30}  # percent of each band's rows
SAMPLE_NAMES = list(SAMPLE_SHARES)
N_BANDS = 10
N_FOLDS = 5
N_REPEATS = 10
MAX_GROUP_ROWS = 5  # the largest near-duplicate group (src/clean.py); bounds every cut's error
SAMPLES_SALT = f"samples|{RANDOM_SEED}"
SMD_ALERT = 0.06  # a standardised mean difference above this starts a search for a bug; never reseed
BALANCE_COLUMNS = ["price", "log_price", "carat", "log_carat", "depth", "table", "x", "y", "z"]
BALANCE_QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)


def fold_salt(repeat: int) -> str:
    return f"folds|{RANDOM_SEED}|{repeat}"


def inner_fold_salt(repeat: int, outer_fold: int) -> str:
    """Salt for the nested-CV inner folds built in guide section 11 from an outer training set."""
    return f"inner|{RANDOM_SEED}|{repeat}|{outer_fold}"


def fold_columns() -> list[str]:
    return [f"repeat_{r}" for r in range(N_REPEATS)]


# ----------------------------------------------------------------------------------------------
# Allocation


def unit_table(flagged: pd.DataFrame) -> pd.DataFrame:
    """One row per group (index group_id, ascending): its raw row count and mean log price."""
    log_price = np.log(flagged["price"].astype("float64"))
    units = pd.DataFrame(
        {
            "rows": flagged.groupby("group_id").size(),
            "mean_log_price": log_price.groupby(flagged["group_id"]).mean(),
        }
    ).sort_index()
    if units["rows"].max() > MAX_GROUP_ROWS:
        raise ValueError(f"a group has {units['rows'].max()} rows; the cut bounds assume at most {MAX_GROUP_ROWS}")
    return units


def price_bands(units: pd.DataFrame) -> pd.Series:
    """Band 0-9 of every group: ten bands of about equal rows, by mean log price, ties by group_id."""
    order = np.lexsort((units.index.to_numpy(), units["mean_log_price"].to_numpy()))
    sizes = units["rows"].to_numpy()[order]
    before = np.cumsum(sizes) - sizes
    total = int(sizes.sum())
    bands = (N_BANDS * (2 * before + sizes)) // (2 * total)  # band holding the midpoint of the group's rows
    return pd.Series(bands, index=units.index[order], name="band").sort_index()


def _hash_order(group_ids: np.ndarray, salt: str) -> np.ndarray:
    keys = [hashlib.sha256(f"{salt}|{gid}".encode()).hexdigest() for gid in group_ids]
    return group_ids[np.argsort(np.array(keys), kind="stable")]


def _cut(sizes: np.ndarray, shares: list[int]) -> np.ndarray:
    """Part (0, 1, ...) of each group, cutting at the boundaries nearest each cumulative share."""
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    total = int(bounds[-1])
    cuts = []
    for cumulative in np.cumsum(shares)[:-1]:
        distance = np.abs(100 * bounds - int(cumulative) * total)  # exact integers
        cuts.append(int(np.argmin(distance)))  # the first, lower boundary on a tie
    return np.searchsorted(np.array(cuts), np.arange(len(sizes)), side="right")


def allocate(units: pd.DataFrame, bands: pd.Series, salt: str, shares: list[int]) -> pd.Series:
    """Part of every group in ``units``: within each band, hash order, then nearest-boundary cuts."""
    if sum(shares) != 100:
        raise ValueError(f"shares must add up to 100 percent, got {shares}")
    parts = []
    band_of = bands.reindex(units.index)
    if band_of.isna().any():
        raise ValueError("every group needs a price band")
    for band in sorted(band_of.unique()):
        ids = _hash_order(units.index[(band_of == band).to_numpy()].to_numpy(), salt)
        parts.append(pd.Series(_cut(units.loc[ids, "rows"].to_numpy(), shares), index=ids))
    return pd.concat(parts).sort_index()


def assign_samples(flagged: pd.DataFrame, units: pd.DataFrame, bands: pd.Series) -> pd.DataFrame:
    """Sample of every raw row: index row_id, columns group_id and sample."""
    part = allocate(units, bands, SAMPLES_SALT, list(SAMPLE_SHARES.values()))
    names = np.array(SAMPLE_NAMES)
    out = flagged[["group_id"]].copy()
    out["sample"] = names[part.reindex(out["group_id"]).to_numpy()]
    return out


def assign_folds(samples: pd.DataFrame, units: pd.DataFrame, bands: pd.Series) -> pd.DataFrame:
    """Fold 0-4 of every raw model-choice row in each of the ten repeats (columns repeat_0-9)."""
    chosen = samples[samples["sample"] == "model_choice"]
    mc_units = units.loc[np.unique(chosen["group_id"].to_numpy())]
    out = chosen[["group_id"]].copy()
    for repeat, column in enumerate(fold_columns()):
        part = allocate(mc_units, bands, fold_salt(repeat), [100 // N_FOLDS] * N_FOLDS)
        out[column] = part.reindex(out["group_id"]).to_numpy()
    return out


def inner_folds(train_group_ids, units: pd.DataFrame, bands: pd.Series, repeat: int, outer_fold: int) -> pd.Series:
    """Inner fold 0-4 of every group in an outer training set, for nested CV (guide section 11).

    Same allocator and price bands, salted by repeat and outer fold, so the inner folds keep each
    group together and are reproducible.
    """
    train_units = units.loc[np.unique(np.asarray(train_group_ids))]
    return allocate(train_units, bands, inner_fold_salt(repeat, outer_fold), [100 // N_FOLDS] * N_FOLDS)


# ----------------------------------------------------------------------------------------------
# Checks


def _deviation_rows(counts: pd.DataFrame, shares: list[int]) -> pd.DataFrame:
    """Rows in each part minus its target, per band (counts: bands x parts)."""
    totals = counts.sum(axis=1).to_numpy()[:, None]
    return counts - totals * np.array(shares)[None, :] / 100


def check_split(flagged: pd.DataFrame, samples: pd.DataFrame, folds: pd.DataFrame, bands: pd.Series) -> None:
    """Raise if any row lacks exactly one sample or fold, a group is divided, or a cut misses its bound."""
    problems = []
    if not samples.index.equals(flagged.index) or samples["sample"].isna().any():
        problems.append("not every raw row has exactly one sample")
    if not samples["group_id"].equals(flagged["group_id"]):
        problems.append("the sample file's group ids differ from the flagged rows'")
    if not set(samples["sample"]) <= set(SAMPLE_NAMES):
        problems.append(f"unknown sample labels {set(samples['sample']) - set(SAMPLE_NAMES)}")
    if (samples.groupby("group_id")["sample"].nunique() > 1).any():
        problems.append("a group spans two samples")
    band = bands.reindex(samples["group_id"]).to_numpy()
    counts = pd.crosstab(band, samples["sample"]).reindex(columns=SAMPLE_NAMES, fill_value=0)
    if (_deviation_rows(counts, list(SAMPLE_SHARES.values())).abs() > MAX_GROUP_ROWS).any().any():
        problems.append("a sample misses its share of a price band by more than five rows")
    model_choice = samples.index[samples["sample"] == "model_choice"]
    if not folds.index.equals(model_choice) or not folds["group_id"].equals(samples.loc[model_choice, "group_id"]):
        problems.append("the fold file does not cover exactly the model-choice rows")
    fold_band = bands.reindex(folds["group_id"]).to_numpy()
    for column in fold_columns():
        values = folds[column]
        if values.isna().any() or not set(values) <= set(range(N_FOLDS)):
            problems.append(f"{column}: a row lacks a fold 0-{N_FOLDS - 1}")
        if (folds.groupby("group_id")[column].nunique() > 1).any():
            problems.append(f"{column}: a group spans two folds")
        fold_counts = pd.crosstab(fold_band, values).reindex(columns=range(N_FOLDS), fill_value=0)
        if (_deviation_rows(fold_counts, [100 // N_FOLDS] * N_FOLDS).abs() > MAX_GROUP_ROWS).any().any():
            problems.append(f"{column}: a fold misses its share of a price band by more than five rows")
    if problems:
        raise ValueError("the split fails its checks:\n  " + "\n  ".join(problems))


# ----------------------------------------------------------------------------------------------
# Balance (guide section 6.2): compares samples column by column, never price with a predictor


def _main_rows(flagged: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    rows = flagged[keep_mask(flagged, "main")].copy()
    rows["sample"] = samples.loc[rows.index, "sample"]
    rows["log_price"] = np.log(rows["price"])
    rows["log_carat"] = np.log(rows["carat"])
    return rows


def _pairs() -> list[tuple[str, str]]:
    return [(a, b) for i, a in enumerate(SAMPLE_NAMES) for b in SAMPLE_NAMES[i + 1:]]


def _smd(a: pd.Series, b: pd.Series) -> float:
    pooled = np.sqrt((a.var() + b.var()) / 2)
    return float((a.mean() - b.mean()) / pooled)


def balance_tables(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    by_sample = {name: rows[rows["sample"] == name] for name in SAMPLE_NAMES}
    smd = pd.DataFrame(
        {f"{a} vs {b}": [_smd(by_sample[a][c], by_sample[b][c]) for c in BALANCE_COLUMNS] for a, b in _pairs()},
        index=BALANCE_COLUMNS,
    )
    quantiles = pd.concat(
        {
            column: pd.DataFrame({name: part[column].quantile(list(BALANCE_QUANTILES)) for name, part in by_sample.items()})
            for column in ("price", "carat")
        }
    )
    grade_rows = []
    for quality, order in GRADE_ORDERS.items():
        for grade in order:
            shares = {name: float((part[quality] == grade).mean()) for name, part in by_sample.items()}
            level_smd = []
            for a, b in _pairs():
                pa, pb = shares[a], shares[b]
                pooled = np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / 2)
                level_smd.append((pa - pb) / pooled if pooled > 0 else 0.0)
            grade_rows.append({"quality": quality, "grade": grade, **shares, "largest_smd": max(abs(v) for v in level_smd)})
    grades = pd.DataFrame(grade_rows)
    return {"smd": smd, "quantiles": quantiles, "grades": grades}


# ----------------------------------------------------------------------------------------------
# Report


def _fmt_int(value) -> str:
    return f"{int(value):,}"


def _cell_code(text: str) -> str:
    """Inline code for a table cell; a pipe would end the cell, so it is escaped."""
    return "`" + text.replace("|", "\\|") + "`"


def _table(headers: list[str], rows: list[list], align: str = "") -> list[str]:
    align = align or "l" + "r" * (len(headers) - 1)
    marks = {"l": "---", "r": "---:", "c": ":---:"}
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(marks[a] for a in align) + " |"]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return out + [""]


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_report(flagged, samples, folds, units, bands, tables, file_hashes) -> str:
    n = len(flagged)
    main_keep = keep_mask(flagged, "main")
    group_rows = units["rows"]
    lines = [
        "# Sample split",
        "",
        "Generated by `venv/bin/python -m src.split`; do not edit by hand. The method is in "
        "[ANALYSIS_PLAN.md](../ANALYSIS_PLAN.md) sections 3 and 10 and in the docstring of `src/split.py`. "
        "The balance checks compare the samples one column at a time and never relate price to a predictor.",
        "",
        f"Environment: Python {platform.python_version()}, pandas {pd.__version__}, NumPy {np.__version__}.",
        "",
        "## 1. Method",
        "",
        f"- **Units:** {len(units):,} stones (`group_id`): {int((group_rows > 1).sum()):,} near-duplicate groups "
        f"of 2 to {int(group_rows.max())} listings and {int((group_rows == 1).sum()):,} rows listed once. Every raw row "
        f"is assigned, {n:,} in all, so the assignment is the same under every cleaning version.",
        f"- **Price bands:** {N_BANDS} bands of about equal row counts by each group's mean log price, ties by "
        "`group_id`. With the rows numbered 0 to N − 1 in that order, a group starting at row s with n rows joins "
        "band ⌊10(2s + n)/(2N)⌋, the band holding the midpoint of its rows (for an even n, its upper middle row). "
        "Used for splitting only, not saved.",
        "- **Order and cuts:** within a band, groups in the order of SHA-256(`<salt>|<group_id>`), cut at the "
        "group boundaries nearest each cumulative share (lower boundary on a tie).",
        f"- **Shares:** model choice {SAMPLE_SHARES['model_choice']}%, significance {SAMPLE_SHARES['significance']}%, "
        f"test {SAMPLE_SHARES['test']}% of every band's rows.",
        f"- **Folds:** {N_FOLDS} folds in each of {N_REPEATS} repeats inside the model-choice sample, by the same "
        "allocator and bands, 20% of each band's model-choice rows per fold. Nested CV applies the same "
        "allocator to each outer training set: five inner folds cut at 20%, 40%, 60% and 80%, salted by repeat "
        "and outer fold (`inner_folds()`). Run `venv/bin/python -m src.validation` to verify the inner folds.",
        "",
        "Seeds and salts (`RANDOM_SEED` = 42 in `src/config.py`):",
        "",
    ]
    salt_rows = [["Samples", _cell_code(SAMPLES_SALT)]]
    salt_rows += [[f"CV repeat {r}", _cell_code(fold_salt(r))] for r in range(N_REPEATS)]
    salt_rows += [["Inner folds (guide section 11)", _cell_code(f"inner|{RANDOM_SEED}|<repeat>|<outer fold>")]]
    lines += _table(["Assignment", "Salt"], salt_rows, "ll")

    lines += ["## 2. Files", ""]
    lines += _table(
        ["File", "Rows", "Columns", "SHA-256"],
        [
            [f"`{SAMPLES_CSV.relative_to(PROJECT_ROOT).as_posix()}`", _fmt_int(len(samples)), "row_id, group_id, sample", f"`{file_hashes['samples']}`"],
            [f"`{CV_FOLDS_CSV.relative_to(PROJECT_ROOT).as_posix()}`", _fmt_int(len(folds)), "row_id, group_id, repeat_0 … repeat_9", f"`{file_hashes['folds']}`"],
        ],
        "lrll",
    )
    lines += [
        "Both files are committed and their hashes recorded in `src/config.py`; `load_samples()`, "
        "`load_model_choice()` and `load_cv_folds()` in `src/data.py` refuse files that differ. `src/data.py` has no "
        "loader for the significance or test rows before the model is locked (guide sections 13 and 14).",
        "",
        "## 3. Samples",
        "",
    ]
    sample_rows = []
    for name in SAMPLE_NAMES:
        in_sample = samples["sample"] == name
        groups = samples.loc[in_sample, "group_id"].unique()
        main_in = in_sample & main_keep
        sample_rows.append(
            [
                name.replace("_", " "),
                _fmt_int(in_sample.sum()),
                f"{100 * in_sample.mean():.2f}%",
                _fmt_int(len(groups)),
                _fmt_int((group_rows.loc[groups] > 1).sum()),
                _fmt_int(main_in.sum()),
                f"{100 * main_in.sum() / main_keep.sum():.2f}%",
            ]
        )
    lines += _table(
        ["Sample", "Raw rows", "Share", "Groups", "Groups listed 2+ times", "Main-version rows", "Share of main"],
        sample_rows,
    )
    band = bands.reindex(samples["group_id"]).to_numpy()
    counts = pd.crosstab(band, samples["sample"]).reindex(columns=SAMPLE_NAMES, fill_value=0)
    deviation = _deviation_rows(counts, list(SAMPLE_SHARES.values()))
    band_price = units.groupby(bands)["mean_log_price"].agg(["min", "max"])
    band_rows = []
    for b in counts.index:
        band_rows.append(
            [
                int(b),
                f"{np.exp(band_price.loc[b, 'min']):,.0f}–{np.exp(band_price.loc[b, 'max']):,.0f}",
                _fmt_int(counts.loc[b].sum()),
                *[f"{_fmt_int(counts.loc[b, s])} ({deviation.loc[b, s]:+.1f})" for s in SAMPLE_NAMES],
            ]
        )
    lines += [
        "Rows per price band, with the difference from each sample's target in brackets (bound ±5 rows). "
        "Prices are the geometric means of a group's listings.",
        "",
    ]
    lines += _table(["Band", "Group price range ($)", "Rows", *[s.replace("_", " ") for s in SAMPLE_NAMES]], band_rows)

    lines += [
        "## 4. Checks",
        "",
        "All passed (the run stops otherwise):",
        "",
        "- every raw row is in exactly one sample, and no group spans two samples;",
        "- in every price band each sample is within five rows of its share;",
        "- every model-choice row has one fold per repeat, no group spans two folds, and in every band each fold "
        "is within five rows of its share;",
        "- a fresh computation reproduces the files exactly.",
        "",
        "## 5. Balance (guide section 6.2)",
        "",
        "Main-version rows. Standardised mean difference (SMD): the gap in means over the pooled standard deviation.",
        "",
    ]
    smd = tables["smd"]
    lines += _table(
        ["Column", *smd.columns.str.replace("_", " ")],
        [[f"`{c}`", *[f"{v:+.4f}" for v in smd.loc[c]]] for c in smd.index],
    )
    q = tables["quantiles"]
    q_rows = []
    for column in ("price", "carat"):
        for level in BALANCE_QUANTILES:
            values = q.loc[(column, level)]
            fmt = (lambda v: f"{v:,.0f}") if column == "price" else (lambda v: f"{v:.2f}")
            q_rows.append([f"`{column}` {round(100 * level)}%", *[fmt(values[s]) for s in SAMPLE_NAMES]])
    lines += ["Quantiles:", ""]
    lines += _table(["Quantile", *[s.replace("_", " ") for s in SAMPLE_NAMES]], q_rows)
    g = tables["grades"]
    lines += ["Share of each grade, and the largest SMD of its indicator between two samples:", ""]
    lines += _table(
        ["Grade", *[s.replace("_", " ") for s in SAMPLE_NAMES], "Largest absolute SMD"],
        [
            [f"{r.quality} {r.grade}", *[f"{100 * getattr(r, s):.2f}%" for s in SAMPLE_NAMES], f"{r.largest_smd:.4f}"]
            for r in g.itertuples(index=False)
        ],
    )
    largest_numeric = smd.abs().max().max()
    where = smd.abs().stack().idxmax()
    largest_grade = g["largest_smd"].max()
    sizes = (samples.loc[main_keep, "sample"]).value_counts()
    weights = flagged.loc[main_keep].groupby("group_id").size()
    design_effect = float((weights**2).sum() / weights.sum())
    chance_sd = float(np.sqrt(design_effect * (1 / sizes["model_choice"] + 1 / sizes["significance"])))
    verdict = (
        "No SMD exceeds it."
        if max(largest_numeric, largest_grade) <= SMD_ALERT
        else "**An SMD exceeds it: look for a bug in the split before using it. Do not reseed.**"
    )
    lines += [
        f"Largest absolute SMD: {largest_numeric:.4f} for numeric columns (`{where[0]}`, {where[1].replace('_', ' ')}) and "
        f"{largest_grade:.4f} for grade indicators. The alert level is {SMD_ALERT}; by chance alone an SMD between two "
        f"35% samples has a standard deviation of about {chance_sd:.3f} for a column shared by a stone's listings "
        f"(design effect {design_effect:.3f}, the row-weighted mean group size). {verdict} "
        "The seed is never changed to improve balance.",
        "",
        "## 6. Cross-validation folds",
        "",
    ]
    fold_rows = []
    for r, column in enumerate(fold_columns()):
        rows_per_fold = folds[column].value_counts().reindex(range(N_FOLDS))
        groups_per_fold = folds.groupby(column)["group_id"].nunique().reindex(range(N_FOLDS))
        fold_rows.append(
            [
                r,
                _cell_code(fold_salt(r)),
                f"{_fmt_int(rows_per_fold.min())}–{_fmt_int(rows_per_fold.max())}",
                f"{_fmt_int(groups_per_fold.min())}–{_fmt_int(groups_per_fold.max())}",
            ]
        )
    lines += [
        f"{len(folds):,} raw model-choice rows; each cleaning version drops its excluded rows from every fold.",
        "",
    ]
    lines += _table(["Repeat", "Salt", "Rows per fold", "Groups per fold"], fold_rows, "rlrr")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------


def build_split(flagged: pd.DataFrame):
    units = unit_table(flagged)
    bands = price_bands(units)
    samples = assign_samples(flagged, units, bands)
    folds = assign_folds(samples, units, bands)
    return units, bands, samples, folds


def _write_csv(frame: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index_label="row_id", lineterminator="\n")


def _read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, index_col="row_id")


def _comparable(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame with text columns as plain objects, so a file read back compares equal to a fresh one."""
    return frame.astype({c: "object" for c in frame.columns if c == "sample"})


def main() -> None:
    flagged = load_flagged()
    units, bands, samples, folds = build_split(flagged)
    check_split(flagged, samples, folds, bands)

    for frame, path in ((samples, SAMPLES_CSV), (folds, CV_FOLDS_CSV)):
        if path.exists():
            if not _comparable(_read_csv(path)).equals(_comparable(frame)):
                raise ValueError(f"{path} differs from a fresh computation of the split; the files are never overwritten")
        else:
            _write_csv(frame, path)
            print(f"Wrote {path.relative_to(PROJECT_ROOT)}")
    stored_samples, stored_folds = _read_csv(SAMPLES_CSV), _read_csv(CV_FOLDS_CSV)
    check_split(flagged, stored_samples, stored_folds, bands)

    file_hashes = {"samples": _sha256(SAMPLES_CSV), "folds": _sha256(CV_FOLDS_CSV)}
    recorded = {"samples": SAMPLES_CSV_SHA256, "folds": CV_FOLDS_CSV_SHA256}
    for name, digest in file_hashes.items():
        if recorded[name] is None:
            print(f"Record in src/config.py: {name} SHA-256 {digest}")
        elif recorded[name] != digest:
            raise ValueError(f"the {name} file's SHA-256 {digest} differs from src/config.py ({recorded[name]})")

    tables = balance_tables(_main_rows(flagged, stored_samples))
    SPLIT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    report = split_report(flagged, stored_samples, stored_folds, units, bands, tables, file_hashes)
    SPLIT_REPORT.write_text(report + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {SPLIT_REPORT.relative_to(PROJECT_ROOT)}")
    counts = stored_samples["sample"].value_counts().reindex(SAMPLE_NAMES)
    print("Raw rows per sample:", ", ".join(f"{k} {v:,}" for k, v in counts.items()))
    print(f"Largest absolute SMD across samples: {tables['smd'].abs().max().max():.4f} (alert above {SMD_ALERT})")


if __name__ == "__main__":
    main()
