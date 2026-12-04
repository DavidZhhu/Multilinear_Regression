"""Design matrices for the candidate terms (ANALYSIS_PLAN.md sections 5, 6 and 10; guide section 3.3).

One builder serves every later step: the score model's 18 terms, the one-hot benchmark and the
three variants named before the exploration. Centring means come from ``Centring.fit`` on the
training rows of the fit that uses them and are passed in, so transforming validation or test rows
never learns anything from those rows.

Importing this module runs src.terms.check() and check_builders(), which compares every built
column with an independent computation, so a change to a term's definition, or to the code that
computes it, stops every later step.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.terms import CANDIDATE_TERMS, CARAT_STEPS, QUALITY_ORDERS, VARIANT_COLUMNS, benchmark_terms, check

TERM_NAMES = [t.name for t in CANDIDATE_TERMS]


def grade_scores(rows: pd.DataFrame) -> pd.DataFrame:
    """Appendix A scores, worst grade 1: cut 1-5 (Fair-Ideal), color 1-7 (J-D), clarity 1-8 (I1-IF)."""
    scores = {}
    for quality, order in QUALITY_ORDERS.items():
        column = rows[quality]
        dtype = column.dtype
        if not (isinstance(dtype, pd.CategoricalDtype) and dtype.ordered and list(dtype.categories) == order):
            raise ValueError(f"{quality} must be an ordered categorical with levels {order}, worst first")
        codes = column.cat.codes
        if (codes < 0).any():
            raise ValueError(f"{quality} has missing grades")
        scores[quality] = (codes + 1).astype("int64")
    return pd.DataFrame(scores, index=rows.index)


def _check_rows(rows: pd.DataFrame) -> None:
    if not (rows[["carat", "x", "y", "z"]] > 0).all().all():
        raise ValueError("every term needs positive carat, x, y and z; build a cleaning version's rows first")


@dataclass(frozen=True)
class Centring:
    """Means subtracted before squaring or multiplying (plan section 5), learned on training rows."""

    log_carat: float
    depth: float
    table: float
    cut: float
    color: float
    clarity: float

    @classmethod
    def fit(cls, train: pd.DataFrame) -> "Centring":
        _check_rows(train)
        scores = grade_scores(train)
        return cls(
            log_carat=float(np.log(train["carat"]).mean()),
            depth=float(train["depth"].mean()),
            table=float(train["table"].mean()),
            cut=float(scores["cut"].mean()),
            color=float(scores["color"].mean()),
            clarity=float(scores["clarity"].mean()),
        )


def _centred(rows: pd.DataFrame, centring: Centring) -> dict[str, pd.Series]:
    scores = grade_scores(rows)
    return {
        "log_carat_c": np.log(rows["carat"]) - centring.log_carat,
        "depth_c": rows["depth"] - centring.depth,
        "table_c": rows["table"] - centring.table,
        "cut_c": scores["cut"] - centring.cut,
        "color_c": scores["color"] - centring.color,
        "clarity_c": scores["clarity"] - centring.clarity,
    }


def build_terms(rows: pd.DataFrame, centring: Centring) -> pd.DataFrame:
    """The score model's 18 columns, in the order of src/terms.py."""
    _check_rows(rows)
    c = _centred(rows, centring)
    columns = {
        "log_carat_c": c["log_carat_c"],
        "log_carat_c_sq": c["log_carat_c"] ** 2,
        "log_volume": np.log(rows["x"] * rows["y"] * rows["z"]),
        "lw_ratio": np.maximum(rows["x"], rows["y"]) / np.minimum(rows["x"], rows["y"]),
        "depth_c": c["depth_c"],
        "depth_c_sq": c["depth_c"] ** 2,
        "table_c": c["table_c"],
        "table_c_sq": c["table_c"] ** 2,
        "cut_c": c["cut_c"],
        "cut_c_sq": c["cut_c"] ** 2,
        "color_c": c["color_c"],
        "color_c_sq": c["color_c"] ** 2,
        "clarity_c": c["clarity_c"],
        "clarity_c_sq": c["clarity_c"] ** 2,
        "carat_x_cut": c["log_carat_c"] * c["cut_c"],
        "carat_x_color": c["log_carat_c"] * c["color_c"],
        "carat_x_clarity": c["log_carat_c"] * c["clarity_c"],
        "table_x_cut": c["table_c"] * c["cut_c"],
    }
    if list(columns) != TERM_NAMES:
        raise ValueError("build_terms() is out of step with CANDIDATE_TERMS in src/terms.py")
    return pd.DataFrame(columns, index=rows.index).astype("float64")


def dummy_columns(rows: pd.DataFrame) -> pd.DataFrame:
    """One 0/1 column per grade above the worst (the benchmark's reference: Fair, J and I1)."""
    grade_scores(rows)  # checks the levels and that no grade is missing
    out = {}
    for quality, order in QUALITY_ORDERS.items():
        for grade in order[1:]:
            out[f"{quality}_{grade.replace(' ', '_')}"] = (rows[quality] == grade).astype("float64")
    return pd.DataFrame(out, index=rows.index)


def build_benchmark(rows: pd.DataFrame, centring: Centring) -> pd.DataFrame:
    """The one-hot benchmark's 46 columns (47 coefficients with the intercept), grouped by term."""
    terms = build_terms(rows, centring)
    dummies = dummy_columns(rows)
    columns = {}
    for name, members in benchmark_terms().items():
        for column in members:
            if column in terms:
                columns[column] = terms[column]
            elif column in dummies:
                columns[column] = dummies[column]
            else:
                left, right = column.split(":")
                columns[column] = terms[left] * dummies[right]
    return pd.DataFrame(columns, index=rows.index).astype("float64")


def build_variants(rows: pd.DataFrame, centring: Centring) -> pd.DataFrame:
    """Columns of the three variants named in plan section 10, in VARIANT_COLUMNS order."""
    _check_rows(rows)
    c = _centred(rows, centring)
    columns = {"log_carat_c_cu": c["log_carat_c"] ** 3}
    for threshold, name in zip(CARAT_STEPS, VARIANT_COLUMNS["carat_steps"], strict=True):
        columns[name] = (rows["carat"] >= threshold).astype("float64")
    columns["clarity_x_color"] = c["clarity_c"] * c["color_c"]
    expected = [column for members in VARIANT_COLUMNS.values() for column in members]
    if list(columns) != expected:
        raise ValueError("build_variants() is out of step with VARIANT_COLUMNS in src/terms.py")
    return pd.DataFrame(columns, index=rows.index).astype("float64")


def check_builders() -> None:
    """Raise if any column the builders compute differs from its definition in src/terms.py.

    Every column of the score model (18), the variants (6) and the one-hot benchmark (46) is
    compared with an independent computation on fixed rows in which the three grades vary
    independently, x is larger, smaller or equal to y, and carat sits on and next to each step.
    """
    cut = ["Fair", "Good", "Very Good", "Premium", "Ideal", "Ideal", "Very Good", "Good", "Premium", "Fair", "Ideal", "Premium"]
    color = ["J", "D", "G", "E", "I", "H", "F", "J", "D", "E", "G", "H"]
    clarity = ["I1", "VS2", "IF", "SI2", "VVS1", "SI1", "VS1", "VVS2", "I1", "IF", "SI1", "VS2"]
    rows = pd.DataFrame(
        {
            "carat": [0.49, 0.5, 0.99, 1.0, 1.49, 1.5, 1.99, 2.0, 2.01, 0.3, 0.7, 3.0],
            "depth": [61.0, 62.0, 61.5, 60.0, 63.0, 62.5, 59.8, 61.2, 64.0, 60.5, 62.2, 61.9],
            "table": [57.0, 56.0, 58.0, 55.0, 59.0, 57.5, 60.0, 54.0, 58.5, 56.5, 57.2, 61.0],
            "x": [5.0, 5.1, 6.4, 6.4, 7.3, 7.4, 8.0, 8.1, 8.2, 4.3, 5.7, 9.3],
            "y": [5.1, 5.0, 6.3, 6.4, 7.2, 7.4, 8.1, 8.0, 8.3, 4.31, 5.69, 9.2],
            "z": [3.1, 3.1, 3.9, 3.9, 4.4, 4.6, 4.9, 5.0, 5.2, 2.6, 3.5, 5.7],
        }
    )
    for quality, values in (("cut", cut), ("color", color), ("clarity", clarity)):
        rows[quality] = pd.Categorical(values, categories=QUALITY_ORDERS[quality], ordered=True)

    # Independent expected values: plain NumPy and Python, no helper from this module.
    lc = np.log(rows["carat"].to_numpy())
    score = {q: np.array([QUALITY_ORDERS[q].index(g) + 1 for g in v], dtype=float) for q, v in (("cut", cut), ("color", color), ("clarity", clarity))}
    depth, table = rows["depth"].to_numpy(), rows["table"].to_numpy()
    x, y, z = rows["x"].to_numpy(), rows["y"].to_numpy(), rows["z"].to_numpy()
    lcc, dc, tc = lc - lc.mean(), depth - depth.mean(), table - table.mean()
    sc = {q: v - v.mean() for q, v in score.items()}
    expected_terms = {
        "log_carat_c": lcc, "log_carat_c_sq": lcc**2, "log_volume": np.log(x) + np.log(y) + np.log(z),
        "lw_ratio": np.where(x >= y, x / y, y / x), "depth_c": dc, "depth_c_sq": dc**2, "table_c": tc, "table_c_sq": tc**2,
        "cut_c": sc["cut"], "cut_c_sq": sc["cut"] ** 2, "color_c": sc["color"], "color_c_sq": sc["color"] ** 2,
        "clarity_c": sc["clarity"], "clarity_c_sq": sc["clarity"] ** 2, "carat_x_cut": lcc * sc["cut"],
        "carat_x_color": lcc * sc["color"], "carat_x_clarity": lcc * sc["clarity"], "table_x_cut": tc * sc["cut"],
    }
    expected_variants = {
        "log_carat_c_cu": lcc**3,
        "carat_ge_050": np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1], dtype=float),
        "carat_ge_100": np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1], dtype=float),
        "carat_ge_150": np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1], dtype=float),
        "carat_ge_200": np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1], dtype=float),
        "clarity_x_color": sc["clarity"] * sc["color"],
    }
    dummies = {
        f"{q}_{g.replace(' ', '_')}": np.array([v == g for v in values], dtype=float)
        for q, values in (("cut", cut), ("color", color), ("clarity", clarity))
        for g in QUALITY_ORDERS[q][1:]
    }
    expected_bench = {name: expected_terms[name] for name in TERM_NAMES[:8]}
    expected_bench.update(dummies)
    for q in QUALITY_ORDERS:
        expected_bench.update({f"log_carat_c:{d}": lcc * v for d, v in dummies.items() if d.startswith(f"{q}_")})
    expected_bench.update({f"table_c:{d}": tc * v for d, v in dummies.items() if d.startswith("cut_")})

    centring = Centring.fit(rows)
    built = {
        "score model": (build_terms(rows, centring), expected_terms),
        "variants": (build_variants(rows, centring), expected_variants),
        "one-hot benchmark": (build_benchmark(rows, centring), expected_bench),
    }
    problems = []
    for label, (frame, expected) in built.items():
        if list(frame.columns) != list(expected):
            problems.append(f"{label}: columns {list(frame.columns)} differ from {list(expected)}")
            continue
        wrong = [c for c in expected if not np.allclose(frame[c].to_numpy(), expected[c], rtol=0, atol=1e-12)]
        if wrong:
            problems.append(f"{label}: {wrong}")
    if problems:
        raise ValueError("src/features.py no longer computes what src/terms.py defines: " + "; ".join(problems))

check()
check_builders()
