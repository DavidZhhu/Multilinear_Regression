"""Exploration of the model-choice sample (guide section 5).

The rules (hypotheses, statistics, thresholds, bootstrap and verdicts) were fixed before this
module existed, in reports/eda_hypotheses.md; the constants below copy them. Only model-choice rows
are read, through load_model_choice(). Outputs:

- reports/eda.md: the report, with every verdict and the descriptive tables;
- reports/figures/eda/*.png: its figures;
- reports/model_choice_constants.json: values learned on the model-choice rows for later
  sections (extreme-value cut-offs, carat quintile and price decile edges, the fixed points);
- outputs/eda/*.csv: working tables, including every bootstrap value (not committed).

Run ``venv/bin/python -m src.eda`` from the repo root; it takes about 20 seconds.
"""
import json
import math
import platform
from dataclasses import dataclass, field
from itertools import permutations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import statsmodels  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.nonparametric.smoothers_lowess import lowess  # noqa: E402

from src.clean import CARAT_PER_MM3, EXTREME_COLUMNS, FLAGS, fit_extreme_cutoffs, flag_extremes  # noqa: E402
from src.config import (  # noqa: E402
    EDA_CONSTANTS,
    EDA_FIGURES,
    EDA_HYPOTHESES,
    EDA_HYPOTHESES_SHA256,
    EDA_OUTPUTS,
    EDA_REPORT,
    PROJECT_ROOT,
    RANDOM_SEED,
)
from src.data import GRADE_ORDERS, load_model_choice, load_samples  # noqa: E402
from src.features import Centring, build_terms, dummy_columns, grade_scores  # noqa: E402
from src.terms import CANDIDATE_TERMS  # noqa: E402

# ----------------------------------------------------------------------------------------------
# The rules, copied from reports/eda_hypotheses.md (sections 1-4)

DELTA = 0.03  # log points, about 3% of price
DRAWS = 500
BOOTSTRAP_SEED = RANDOM_SEED
GRID_POINTS = 201
SLOPE_THRESHOLD = 1 + DELTA / math.log(2)  # H1: price per carat rises by >= delta per doubling
VIF_THRESHOLD = 10.0  # H2
DOLLAR_SPREAD_RATIO = 3.0  # H5, part a
LOG_SPREAD_BAND = (2 / 3, 3 / 2)  # H5, part b
PAIR_CORRELATION = (0.20, 0.05)  # H8: predicted at or above, ruled out below
SPARSE_STONES = 30  # descriptive cells with fewer stones are marked too sparse to read
QUALITIES = list(GRADE_ORDERS)
VIEWS = ("listing", "stone")
# What changed in the report after the first run (commit 6fc428a), each with its reason. None of
# these changes a statistic or a verdict.
DEVIATIONS: list[str] = [
    "The first run left out the unwinsorised H7 S_a that the rules ask for beside the verdict. It is now reported in "
    "both views, after Figure 12.",
    "The first run gave H4's companion statistic in the listing view only, and counted only listings for stones of 2 "
    "and 3 carats or more and for the most common carat values. Both views and the stone counts are now shown.",
    "The first run drew ±2 standard-error bars in Figure 12's middle panel and printed coefficients and standard errors "
    "in the H8 side table. The rules allow standard errors only for H8's ratio, so the panel now shows the two means and "
    "the table only the ratios; the coefficients and standard errors stay in `outputs/eda/se_ratios.csv`.",
    "After the first run the figures were redrawn after an independent review: legends moved off the data, clearer "
    "labels and log-scale ticks, table binned on its recorded whole numbers, sparse cells marked or left as gaps, R4's "
    "table × cut term added to Figure 10's by-cut partial residuals, and Figure 12's x = y group merged into x ≤ y, as "
    "in H7.",
    "Section 6 was added after the first run. It is post hoc and descriptive.",
]


@dataclass(frozen=True)
class Part:
    """One statistic of a hypothesis, with the regions it predicts and rules out."""

    hypothesis: str
    label: str
    key: str
    statistic: str
    kind: str  # "ge", "abs_ge", "abs_lt", "band" or "two"
    threshold: float | tuple[float, float]
    bears_on: str
    listing_only: bool = False
    digits: int = 4  # decimals shown in the report


PARTS = (
    Part("H1", "S1", "h1_slope", "Slope of log carat in R0", "ge", SLOPE_THRESHOLD, "terms 1-2"),
    Part("H1", "S2", "h1_bend", "Largest gap between R1 and R0 fitted log price, carat P1–P99", "ge", DELTA, "terms 1-2"),
    Part("H2", "S", "h2_min_vif", "Smaller VIF of `log_carat_c` and `log_volume` (18 columns)", "ge", VIF_THRESHOLD, "terms 1 and 3", digits=0),
    *(
        Part(f"H3a-{q}", "S", f"h3a_{q}", f"{q} grade-step price, quintile 5 minus quintile 1 (R5)", "abs_ge", DELTA, "terms 15-17")
        for q in QUALITIES
    ),
    *(
        Part(f"H3b-{q}", "S", f"h3b_{q}", f"{q}: largest departure of one-hot effects from a line", "abs_ge", DELTA, "terms 9-14; one-hot benchmark")
        for q in QUALITIES
    ),
    Part("H4-depth", "S", "h4_depth", "Depth peak above the higher end, P5–P95 (R4)", "ge", DELTA, "terms 5-6"),
    Part("H4-table", "S", "h4_table", "Table peak above the higher end, P5–P95 (R4)", "ge", DELTA, "terms 7-8"),
    Part("H5", "S_a", "h5_dollars", "Top over bottom decile residual spread, dollars (L)", "ge", DOLLAR_SPREAD_RATIO, "log target", digits=2),
    Part("H5", "S_b", "h5_logs", "Top over bottom decile residual spread, logs (R2)", "band", LOG_SPREAD_BAND, "log target", digits=3),
    Part("H6", "S", "h6", "Change across the table IQR per cut grade step (R4's table × cut)", "abs_ge", DELTA, "term 18"),
    Part("H7", "S_a", "h7_roundness", "Winsorised `lw_ratio` coefficient × (P99 − P1)", "abs_ge", DELTA, "term 4"),
    Part("H7", "S_b", "h7_order", "Coefficient of x > y (against x ≤ y)", "abs_lt", DELTA, "term 4"),
    Part("H8", "S", "h8", "Correlation of R4 residuals within a stone's listings", "two", PAIR_CORRELATION, "covariance estimator", True, 3),
)

# ----------------------------------------------------------------------------------------------
# Figure style (dataviz reference palette, light surface; static figures, so tables give the values)

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3, in order
WASH = "#f0efec"
ORDINAL5 = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281")  # validated with --ordinal
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_sequential",
    ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"],
)
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#104281", "#5598e7", WASH, "#ec835a", "#a12a2a"])


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "axes.labelcolor": INK2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": INK2,
            "ytick.labelcolor": INK2,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 8,
            "text.color": INK,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def _save(fig, name: str) -> str:
    EDA_FIGURES.mkdir(parents=True, exist_ok=True)
    path = EDA_FIGURES / name
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    return path.relative_to(EDA_REPORT.parent).as_posix()


THOUSANDS = FuncFormatter(lambda value, _: f"{value:,.0f}")
PLAIN = FuncFormatter(lambda value, _: f"{value:g}")


def _grade_labels(order) -> list[str]:
    return [grade.replace(" ", "\n") for grade in order]


def _note(ax, text: str, loc: str = "upper right") -> None:
    x, ha = (0.98, "right") if "right" in loc else (0.02, "left")
    y, va = (0.97, "top") if "upper" in loc else (0.03, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=7.5, color=INK2, linespacing=1.4)


# ----------------------------------------------------------------------------------------------
# Data


@dataclass
class Prepared:
    rows: pd.DataFrame
    y: np.ndarray  # log price
    price: np.ndarray
    carat: np.ndarray
    stone: np.ndarray  # stone index 0..G-1, stones in ascending group_id
    n_stones: int
    listings: np.ndarray  # listings of each row's stone among these rows
    base: dict  # view -> base weight per row
    X: dict  # design matrices (intercept first)
    centring: dict
    fixed: dict
    grids: dict
    bottom: np.ndarray
    top: np.ndarray
    not_extreme: np.ndarray
    cutoffs: pd.DataFrame
    extremes: pd.DataFrame
    pairs: tuple
    columns: dict = field(default_factory=dict)


def prepare(rows: pd.DataFrame) -> Prepared:
    rows = rows.sort_index()
    n = len(rows)
    carat = rows["carat"].to_numpy(float)
    price = rows["price"].to_numpy(float)
    y = np.log(price)
    lc = np.log(carat)
    _, stone = np.unique(rows["group_id"].to_numpy(), return_inverse=True)
    n_stones = int(stone.max()) + 1
    listings = np.bincount(stone)[stone]
    base = {"listing": np.ones(n), "stone": 1.0 / listings}

    scores = grade_scores(rows)
    s = {q: scores[q].to_numpy(float) for q in QUALITIES}
    depth, table = rows["depth"].to_numpy(float), rows["table"].to_numpy(float)
    x, yy, z = (rows[c].to_numpy(float) for c in ("x", "y", "z"))
    centring = {
        "log_carat": lc.mean(),
        "depth": depth.mean(),
        "table": table.mean(),
        **{q: s[q].mean() for q in QUALITIES},
    }
    lcc = lc - centring["log_carat"]
    dc, tc = depth - centring["depth"], table - centring["table"]
    sc = {q: s[q] - centring[q] for q in QUALITIES}
    lw = np.maximum(x, yy) / np.minimum(x, yy)
    one = np.ones(n)
    dummies = dummy_columns(rows)

    X, columns = {}, {}
    score_names = [f"{q}_c" for q in QUALITIES]
    columns["R0"] = ["intercept", "log_carat_c"]
    columns["R1"] = columns["R0"] + ["log_carat_c_sq"]
    columns["R2"] = columns["R1"] + score_names + [f"{name}_sq" for name in score_names]
    columns["R3"] = columns["R1"] + list(dummies.columns)
    depth_table = ["depth_c", "depth_c_sq", "table_c", "table_c_sq", "table_x_cut"]
    columns["R4"] = columns["R3"] + depth_table
    columns["R5"] = columns["R2"] + depth_table
    columns["L"] = ["intercept", "carat", "cut_score", "color_score", "clarity_score"]
    columns["H7"] = columns["R4"] + ["lw_ratio (winsorised at P1, P99)", "x > y"]
    columns["H7_raw"] = columns["R4"] + ["lw_ratio", "x > y"]
    X["R0"] = np.column_stack([one, lcc])
    X["R1"] = np.column_stack([one, lcc, lcc**2])
    X["R2"] = np.column_stack([X["R1"], *(sc[q] for q in QUALITIES), *(sc[q] ** 2 for q in QUALITIES)])
    X["R3"] = np.column_stack([X["R1"], dummies.to_numpy(float)])
    depth_table_columns = [dc, dc**2, tc, tc**2, tc * sc["cut"]]
    X["R4"] = np.column_stack([X["R3"], *depth_table_columns])
    X["R5"] = np.column_stack([X["R2"], *depth_table_columns])
    X["L"] = np.column_stack([one, carat, s["cut"], s["color"], s["clarity"]])
    lw_p1, lw_p99 = float(np.percentile(lw, 1)), float(np.percentile(lw, 99))
    x_larger = (x > yy).astype(float)
    X["H7"] = np.column_stack([X["R4"], np.clip(lw, lw_p1, lw_p99), x_larger])
    X["H7_raw"] = np.column_stack([X["R4"], lw, x_larger])
    terms = build_terms(rows, Centring.fit(rows))
    X["terms18"] = terms.to_numpy(float)
    columns["terms18"] = list(terms.columns)
    for name, matrix in X.items():
        if matrix.shape[1] != len(columns[name]):
            raise ValueError(f"design {name} has {matrix.shape[1]} columns, named {len(columns[name])}")

    pct = lambda values, q: float(np.percentile(values, q))  # noqa: E731
    fixed = {
        "carat_p1": pct(carat, 1),
        "carat_p99": pct(carat, 99),
        **{f"carat_q{q}": pct(carat, q) for q in (20, 40, 60, 80)},
        "depth_p5": pct(depth, 5),
        "depth_p95": pct(depth, 95),
        "table_p5": pct(table, 5),
        "table_p95": pct(table, 95),
        "table_p25": pct(table, 25),
        "table_p75": pct(table, 75),
        "lw_p1": pct(lw, 1),
        "lw_p99": pct(lw, 99),
    }
    grids = {
        "log_carat_c": np.linspace(math.log(fixed["carat_p1"]), math.log(fixed["carat_p99"]), GRID_POINTS) - centring["log_carat"],
        "depth": np.linspace(fixed["depth_p5"], fixed["depth_p95"], GRID_POINTS),
        "table": np.linspace(fixed["table_p5"], fixed["table_p95"], GRID_POINTS),
    }
    bottom = carat <= fixed["carat_q20"]
    top = carat > fixed["carat_q80"]

    cutoffs = fit_extreme_cutoffs(rows)
    extremes = flag_extremes(rows, cutoffs)
    not_extreme = (~extremes["extreme_any"]).to_numpy(float)

    order = np.argsort(stone, kind="stable")
    bounds = np.flatnonzero(np.diff(stone[order])) + 1
    pi, pj = [], []
    for members in np.split(order, bounds):
        if len(members) > 1:
            for a, b in permutations(members, 2):
                pi.append(a)
                pj.append(b)
    pairs = (np.array(pi, dtype=int), np.array(pj, dtype=int))

    return Prepared(
        rows=rows, y=y, price=price, carat=carat, stone=stone, n_stones=n_stones, listings=listings, base=base,
        X=X, centring=centring, fixed=fixed, grids=grids, bottom=bottom, top=top, not_extreme=not_extreme,
        cutoffs=cutoffs, extremes=extremes, pairs=pairs, columns=columns,
    )


# ----------------------------------------------------------------------------------------------
# Statistics


def wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least squares; rows with zero weight drop out."""
    root = np.sqrt(w)
    return np.linalg.lstsq(X * root[:, None], y * root, rcond=None)[0]


def vifs(Z: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Variance inflation factors: the diagonal of the inverse weighted correlation matrix."""
    total = w.sum()
    mean = (w[:, None] * Z).sum(axis=0) / total
    centred = Z - mean
    cov = (centred * w[:, None]).T @ centred / total
    sd = np.sqrt(np.diag(cov))
    return np.diag(np.linalg.inv(cov / np.outer(sd, sd)))


def decile_spread(fitted: np.ndarray, resid: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted residual SD in each of ten deciles of equal weight, ordered by fitted value."""
    keep = w > 0
    f, r, ww = fitted[keep], resid[keep], w[keep]
    order = np.argsort(f, kind="stable")
    r, ww = r[order], ww[order]
    cum = np.cumsum(ww)
    decile = np.minimum(9, np.floor(10 * (cum - ww / 2) / cum[-1])).astype(int)
    out = np.empty(10)
    for d in range(10):
        m = decile == d
        mean = np.average(r[m], weights=ww[m])
        out[d] = math.sqrt(np.average((r[m] - mean) ** 2, weights=ww[m]))
    return out


def weighted_corr(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    ma, mb = np.average(a, weights=w), np.average(b, weights=w)
    cov = np.average((a - ma) * (b - mb), weights=w)
    return float(cov / math.sqrt(np.average((a - ma) ** 2, weights=w) * np.average((b - mb) ** 2, weights=w)))


def grade_departures(b3: np.ndarray) -> dict[str, np.ndarray]:
    """For each quality, R3's grade effects minus an unweighted least-squares line through them."""
    out, position = {}, 3  # intercept, log carat and its square come first
    for quality in QUALITIES:
        levels = len(GRADE_ORDERS[quality])
        effects = np.concatenate([[0.0], b3[position : position + levels - 1]])
        position += levels - 1
        score = np.arange(1, levels + 1, dtype=float)
        A = np.column_stack([np.ones(levels), score])
        out[quality] = effects - A @ np.linalg.lstsq(A, effects, rcond=None)[0]
    return out


def _component_columns(p: Prepared, measure: str) -> tuple[int, int]:
    names = p.columns["R4"]
    return names.index(f"{measure}_c"), names.index(f"{measure}_c_sq")


def _peak(b: np.ndarray, p: Prepared, measure: str) -> float:
    linear, square = _component_columns(p, measure)
    v = p.grids[measure] - p.centring[measure]
    f = b[linear] * v + b[square] * v**2
    return float(f.max() - max(f[0], f[-1]))


def statistics(p: Prepared, w: np.ndarray, gstar: dict | None, with_pairs: bool) -> tuple[dict, dict]:
    """Every hypothesis statistic for one set of weights, plus the H3b departures."""
    s = {}
    b0, b1 = wls(p.X["R0"], p.y, w), wls(p.X["R1"], p.y, w)
    g = p.grids["log_carat_c"]
    gap = (b1[0] + b1[1] * g + b1[2] * g**2) - (b0[0] + b0[1] * g)
    s["h1_slope"] = b0[1]
    s["h1_bend"] = float(np.abs(gap).max())

    v = vifs(p.X["terms18"], w)
    s["h2_vif_log_carat"], s["h2_vif_log_volume"] = v[0], v[2]
    s["h2_min_vif"] = min(v[0], v[2])

    b_bottom = wls(p.X["R5"][p.bottom], p.y[p.bottom], w[p.bottom])
    b_top = wls(p.X["R5"][p.top], p.y[p.top], w[p.top])
    for k, quality in enumerate(QUALITIES):
        s[f"h3a_{quality}"] = b_top[3 + k] - b_bottom[3 + k]
        s[f"h3a_{quality}_bottom"], s[f"h3a_{quality}_top"] = b_bottom[3 + k], b_top[3 + k]

    departures = grade_departures(wls(p.X["R3"], p.y, w))
    for quality in QUALITIES:
        d = departures[quality]
        index = int(np.argmax(np.abs(d))) if gstar is None else gstar[quality]
        s[f"h3b_{quality}"] = d[index]

    b4 = wls(p.X["R4"], p.y, w)
    s["h4_depth"], s["h4_table"] = _peak(b4, p, "depth"), _peak(b4, p, "table")
    b4x = wls(p.X["R4"], p.y, w * p.not_extreme)
    s["h4_depth_no_extremes"], s["h4_table_no_extremes"] = _peak(b4x, p, "depth"), _peak(b4x, p, "table")

    bl = wls(p.X["L"], p.price, w)
    spread_l = decile_spread(p.X["L"] @ bl, p.price - p.X["L"] @ bl, w)
    b2 = wls(p.X["R2"], p.y, w)
    spread_2 = decile_spread(p.X["R2"] @ b2, p.y - p.X["R2"] @ b2, w)
    s["h5_dollars"], s["h5_logs"] = spread_l[9] / spread_l[0], spread_2[9] / spread_2[0]

    s["h6"] = b4[p.columns["R4"].index("table_x_cut")] * (p.fixed["table_p75"] - p.fixed["table_p25"])

    b7 = wls(p.X["H7"], p.y, w)
    span = p.fixed["lw_p99"] - p.fixed["lw_p1"]
    s["h7_roundness"] = b7[-2] * span
    s["h7_order"] = b7[-1]
    s["h7_roundness_raw"] = wls(p.X["H7_raw"], p.y, w)[-2] * span

    if with_pairs:
        resid = p.y - p.X["R4"] @ b4
        pi, pj = p.pairs
        s["h8"] = weighted_corr(resid[pi], resid[pj], w[pi])
    return s, departures


def run_hypotheses(p: Prepared) -> dict:
    """Full-sample estimates, the 500 bootstrap draws and the verdicts, in both views."""
    estimates, departures, gstar = {}, {}, {}
    for view in VIEWS:
        estimates[view], departures[view] = statistics(p, p.base[view], None, view == "listing")
        gstar[view] = {q: int(np.argmax(np.abs(departures[view][q]))) for q in QUALITIES}

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = {view: [] for view in VIEWS}
    for _ in range(DRAWS):
        counts = np.bincount(rng.integers(0, p.n_stones, size=p.n_stones), minlength=p.n_stones)
        frequency = counts[p.stone].astype(float)
        for view in VIEWS:
            draws[view].append(statistics(p, p.base[view] * frequency, gstar[view], view == "listing")[0])
    draws = {view: pd.DataFrame(values) for view, values in draws.items()}
    intervals = {
        view: draws[view].quantile([0.025, 0.975]).T.rename(columns={0.025: "low", 0.975: "high"}) for view in VIEWS
    }
    return {"estimates": estimates, "departures": departures, "gstar": gstar, "draws": draws, "intervals": intervals}


def classify(part: Part, low: float, high: float) -> str:
    t = part.threshold
    if part.kind == "ge":
        return "consistent" if low >= t else "not consistent" if high < t else "inconclusive"
    if part.kind == "abs_ge":
        if low >= t or high <= -t:
            return "consistent"
        return "not consistent" if (low > -t and high < t) else "inconclusive"
    if part.kind == "abs_lt":
        if low > -t and high < t:
            return "consistent"
        return "not consistent" if (low >= t or high <= -t) else "inconclusive"
    if part.kind == "band":
        lo, hi = t
        if low >= lo and high <= hi:
            return "consistent"
        return "not consistent" if (high < lo or low > hi) else "inconclusive"
    if part.kind == "two":
        predicted, ruled_out = t
        return "consistent" if low >= predicted else "not consistent" if high < ruled_out else "inconclusive"
    raise ValueError(f"unknown kind {part.kind}")


def combine(verdicts: list[str]) -> str:
    if all(v == "consistent" for v in verdicts):
        return "consistent"
    if any(v == "not consistent" for v in verdicts):
        return "not consistent"
    return "inconclusive"


def verdict_table(results: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per part and view; and one row per hypothesis with its final verdict."""
    rows = []
    for part in PARTS:
        for view in VIEWS:
            if part.listing_only and view != "listing":
                continue
            low, high = results["intervals"][view].loc[part.key, ["low", "high"]]
            rows.append(
                {
                    "hypothesis": part.hypothesis,
                    "part": part.label,
                    "key": part.key,
                    "view": view,
                    "estimate": results["estimates"][view][part.key],
                    "low": low,
                    "high": high,
                    "verdict": classify(part, low, high),
                }
            )
    parts = pd.DataFrame(rows)
    final = []
    for hypothesis, group in parts.groupby("hypothesis", sort=False):
        by_view = {view: combine(list(g["verdict"])) for view, g in group.groupby("view", sort=False)}
        values = set(by_view.values())
        verdict = values.pop() if len(values) == 1 else "inconclusive (depends on weighting)"
        final.append({"hypothesis": hypothesis, **{f"{v} view": by_view.get(v, "") for v in VIEWS}, "verdict": verdict})
    return parts, pd.DataFrame(final)


# ----------------------------------------------------------------------------------------------
# Descriptive tables (no verdicts)


def carat_quintile(p: Prepared) -> np.ndarray:
    edges = [p.fixed[f"carat_q{q}"] for q in (20, 40, 60, 80)]
    return np.searchsorted(edges, p.carat, side="left")  # 0..4; carat <= q20 is quintile 0


def univariate(p: Prepared) -> pd.DataFrame:
    out = {}
    for name, values in (("price", p.price), ("log price", p.y)):
        out[name] = {
            "mean": values.mean(),
            "SD": values.std(ddof=1),
            "skewness": stats.skew(values),
            "excess kurtosis": stats.kurtosis(values),
            **{f"P{q:g}": np.percentile(values, q) for q in (1, 50, 90, 95, 99, 99.9)},
            "max": values.max(),
        }
    return pd.DataFrame(out)


def common_carats(p: Prepared, top: int = 8) -> pd.DataFrame:
    carat = pd.Series(p.carat).round(2)
    listings = carat.value_counts().head(top)
    stones = pd.Series(p.base["stone"]).groupby(carat.to_numpy()).sum()
    return pd.DataFrame(
        {
            "carat": listings.index,
            "share": listings.to_numpy() / len(p.carat),
            "stone share": stones.reindex(listings.index).to_numpy() / p.n_stones,
        }
    )


def largest_price_gap(p: Prepared, below: float = 5_000) -> tuple[float, float]:
    """The widest range of whole-dollar prices below ``below`` that no listing takes."""
    prices = np.unique(p.price[p.price < below])
    k = int(np.argmax(np.diff(prices)))
    return float(prices[k] + 1), float(prices[k + 1] - 1)


def flagged_tables(p: Prepared, every_row: pd.DataFrame) -> dict:
    """Flags among the model-choice rows: exclusions, other flags and the extreme-value screen."""
    excluded = every_row.loc[~every_row.index.isin(p.rows.index)]
    reasons = excluded[FLAGS[:3]].apply(lambda r: ", ".join(f for f in FLAGS[:3] if r[f]), axis=1)
    screen = p.extremes.drop(columns="extreme_any")
    per_column = pd.DataFrame(
        {
            "robust z": [int(screen[f"{c}_robust_z"].sum()) for c in EXTREME_COLUMNS],
            "IQR": [int(screen[f"{c}_iqr"].sum()) for c in EXTREME_COLUMNS],
            "either": [int((screen[f"{c}_robust_z"] | screen[f"{c}_iqr"]).sum()) for c in EXTREME_COLUMNS],
        },
        index=list(EXTREME_COLUMNS),
    )
    half_carat = [36652, 36653, 41020, 41021, 43425, 43426]
    present = [r for r in half_carat if r in p.rows.index]
    ratio = p.rows["carat"] / (CARAT_PER_MM3 * p.rows["x"] * p.rows["y"] * p.rows["z"])
    return {
        "excluded": pd.DataFrame({"reasons": reasons}),
        "other_flags": {
            flag: int(p.rows[flag].sum()) for flag in ("depth_mismatch", "exact_duplicate", "near_duplicate")
        },
        "screen": per_column,
        "screened_rows": int(p.extremes["extreme_any"].sum()),
        "half_carat": pd.DataFrame(
            {
                "carat_to_estimate": ratio.loc[present],
                "flagged": p.extremes.loc[present, "carat_to_estimate_robust_z"] | p.extremes.loc[present, "carat_to_estimate_iqr"],
            }
        ),
        "half_carat_elsewhere": len(half_carat) - len(present),
    }


def grade_counts(p: Prepared) -> pd.DataFrame:
    quint = carat_quintile(p)
    weight = p.base["stone"]
    rows = []
    for quality, order in GRADE_ORDERS.items():
        values = p.rows[quality].to_numpy()
        for grade in order:
            m = values == grade
            row = {"quality": quality, "grade": grade, "listings": int(m.sum()), "stones": float(weight[m].sum())}
            for q in range(5):
                mq = m & (quint == q)
                row[f"Q{q + 1} listings"] = int(mq.sum())
                row[f"Q{q + 1} stones"] = float(weight[mq].sum())
            rows.append(row)
    return pd.DataFrame(rows)


def correlation_matrices(p: Prepared) -> tuple[pd.DataFrame, pd.DataFrame]:
    r = p.rows
    volume = r["x"] * r["y"] * r["z"]
    levels = pd.DataFrame(
        {"price": r["price"], "carat": r["carat"], "x": r["x"], "y": r["y"], "z": r["z"], "x·y·z": volume, "depth": r["depth"], "table": r["table"]}
    )
    logs = pd.DataFrame(
        {
            "log price": np.log(r["price"]),
            "log carat": np.log(r["carat"]),
            "log x": np.log(r["x"]),
            "log y": np.log(r["y"]),
            "log z": np.log(r["z"]),
            "log x·y·z": np.log(volume),
            "depth": r["depth"],
            "table": r["table"],
        }
    )
    return levels.corr(), logs.corr()


def size_vifs(p: Prepared) -> pd.Series:
    r = p.rows
    Z = np.column_stack([r["carat"], r["x"], r["y"], r["z"], r["x"] * r["y"] * r["z"]]).astype(float)
    return pd.Series(vifs(Z, np.ones(len(r))), index=["carat", "x", "y", "z", "x·y·z"])


def term_vifs(p: Prepared) -> pd.DataFrame:
    return pd.DataFrame({view: vifs(p.X["terms18"], p.base[view]) for view in VIEWS}, index=p.columns["terms18"])


def within_stone(p: Prepared) -> dict:
    """Price differences among listings of the same stone (stones listed at least twice)."""
    pi, pj = p.pairs
    once = pi < pj  # each unordered pair once
    a, b = pi[once], pj[once]
    gap = np.abs(p.y[a] - p.y[b])
    same_cut = p.rows["cut"].to_numpy()[a] == p.rows["cut"].to_numpy()[b]
    x, yy = p.rows["x"].to_numpy(), p.rows["y"].to_numpy()
    swapped = (x[a] != x[b]) | (yy[a] != yy[b])  # same stone, so the two diameters are swapped
    table = []
    for label, mask in (
        ("same cut, same x/y order", same_cut & ~swapped),
        ("same cut, x and y swapped", same_cut & swapped),
        ("different cut", ~same_cut),
        ("all pairs", np.ones_like(same_cut)),
    ):
        g = gap[mask]
        table.append(
            {
                "pairs": int(mask.sum()),
                "median |gap|": float(np.median(g)) if len(g) else np.nan,
                "mean |gap|": float(g.mean()) if len(g) else np.nan,
                "share above delta": float((g > DELTA).mean()) if len(g) else np.nan,
                "label": label,
            }
        )
    return {"pairs": pd.DataFrame(table).set_index("label"), "gaps": gap, "same_cut": same_cut, "swapped": swapped}


def se_ratios(p: Prepared) -> pd.DataFrame:
    model = sm.OLS(p.y, p.X["R4"])
    clustered = model.fit(cov_type="cluster", cov_kwds={"groups": p.stone})
    hc3 = model.fit(cov_type="HC3")
    return pd.DataFrame(
        {"coefficient": clustered.params, "cluster SE": clustered.bse, "HC3 SE": hc3.bse, "ratio": clustered.bse / hc3.bse},
        index=p.columns["R4"],
    )


# Post hoc: chosen after the first run, to describe patterns the figures showed (no verdicts).
PRICE_TIERS = (0, 900, 2_300, 10_000, math.inf)  # by the cheaper listing's price
CARAT_BANDS = (0.0, 1.0, 1.5, 2.0, 2.5, math.inf)


def _band(left: float, right: float, money: bool = False) -> str:
    show = (lambda v: f"${v:,.0f}") if money else (lambda v: f"{v:g}")
    if not math.isfinite(right):
        return f"{show(left)} or more"
    return f"under {show(right)}" if left == 0 else f"{show(left)} to under {show(right)}"


def repeat_listing_tiers(p: Prepared) -> dict:
    """How the two prices of a stone listed exactly twice relate (post hoc)."""
    rows = p.rows.assign(stone_listings=p.listings)
    pairs = rows[rows["stone_listings"] == 2].sort_values(["group_id", "price"], kind="stable")
    grouped = pairs.groupby("group_id")
    low, high = grouped.nth(0).set_index("group_id"), grouped.nth(1).set_index("group_id")
    ratio = high["price"] / low["price"]
    tied = ratio == 1
    swapped = low["x"] != high["x"]  # the same two diameters, so a difference means x and y are swapped
    cut_differs = high["cut"] != low["cut"]
    better_cut = high["cut"].cat.codes > low["cut"].cat.codes
    usable = swapped & ~tied
    tier = pd.cut(low["price"], PRICE_TIERS, right=False)
    table = []
    for interval in tier.cat.categories:
        for size, in_size in (("under 1 carat", low["carat"] < 1), ("1 carat or more", low["carat"] >= 1)):
            mask = usable & (tier == interval) & in_size
            n = int(mask.sum())
            if not n:
                continue
            differs = mask & cut_differs
            table.append(
                {
                    "cheaper listing's price": _band(interval.left, interval.right, money=True),
                    "size": size,
                    "stones": n,
                    "median ratio": float(ratio[mask].median()),
                    "ratio P5": float(ratio[mask].quantile(0.05)),
                    "ratio P95": float(ratio[mask].quantile(0.95)),
                    "dearer has x > y": float((high.loc[mask, "x"] > high.loc[mask, "y"]).mean()),
                    "cut differs": float(cut_differs[mask].mean()),
                    "dearer has the better cut": float(better_cut[differs].mean()) if differs.any() else math.nan,
                }
            )
    differs = usable & cut_differs
    return {
        "table": pd.DataFrame(table),
        "pairs": len(ratio),
        "ties": int(tied.sum()),
        "same_order": int((~swapped & ~tied).sum()),
        "usable": int(usable.sum()),
        "better_cut": (int((better_cut & differs).sum()), int(differs.sum())),
    }


def copy_treatments(p: Prepared, results: dict) -> pd.DataFrame:
    """Listing-view point estimates of the statistics repeat listings move, under four treatments (post hoc)."""
    rows = p.rows.assign(position=np.arange(len(p.rows)))
    ordered = rows.sort_values(["group_id", "price"], kind="stable").groupby("group_id")["position"]
    every = np.arange(len(rows))
    treatments = {
        "every listing (the listing view)": np.ones(len(rows)),
        "the cheapest listing of each stone": np.isin(every, ordered.first().to_numpy()).astype(float),
        "the dearest listing of each stone": np.isin(every, ordered.last().to_numpy()).astype(float),
        "stones listed once only": (p.listings == 1).astype(float),
    }
    keys = ("h1_bend", "h3a_cut", "h3b_cut", "h7_roundness", "h7_order")
    out = []
    for label, w in treatments.items():
        estimates = statistics(p, w, results["gstar"]["listing"], with_pairs=False)[0]
        out.append({"rows": label, "listings": int(w.sum()), **{k: estimates[k] for k in keys}})
    return pd.DataFrame(out)


def price_ceiling(p: Prepared, fits: dict) -> dict:
    """Listings by carat band near the data's maximum price, with R0's and R4's mean residuals (post hoc)."""
    resid0 = p.y - p.X["R0"] @ fits["R0"]
    resid4 = p.y - p.X["R4"] @ fits["R4"]
    band = pd.cut(pd.Series(p.carat), CARAT_BANDS, right=False)
    table = []
    for interval, members in pd.Series(np.arange(len(p.carat))).groupby(band.to_numpy(), observed=False):
        idx = members.to_numpy()
        if not len(idx):
            continue
        table.append(
            {
                "carat band": _band(interval.left, interval.right),
                "listings": len(idx),
                "share priced $15,000 or more": float((p.price[idx] >= 15_000).mean()),
                "max price": float(p.price[idx].max()),
                "mean R0 residual": float(resid0[idx].mean()),
                "mean R4 residual": float(resid4[idx].mean()),
            }
        )
    large = p.carat >= 1.5
    edges = np.arange(12_000, p.price.max() + 500, 500)
    counts, _ = np.histogram(p.price[large], bins=edges)
    return {
        "table": pd.DataFrame(table),
        "density": list(zip(edges[:-1], counts)),
        "max": float(p.price.max()),
        "at_max": int((p.price == p.price.max()).sum()),
        "very_large": int((p.carat >= 2.5).sum()),
    }


def duan_by_quintile(p: Prepared) -> pd.DataFrame:
    b4 = wls(p.X["R4"], p.y, p.base["listing"])
    resid = p.y - p.X["R4"] @ b4
    quint = carat_quintile(p)
    rows = [{"quintile": f"Q{q + 1}", "listings": int((quint == q).sum()), "Duan factor": float(np.exp(resid[quint == q]).mean())} for q in range(5)]
    rows.append({"quintile": "all", "listings": len(resid), "Duan factor": float(np.exp(resid).mean())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Figures


def _hexbin(ax, x, y, gridsize=60):
    return ax.hexbin(x, y, gridsize=gridsize, bins="log", mincnt=1, cmap=SEQUENTIAL, linewidths=0)


def _smooth(ax, x, y, label="smoothed curve (visual aid only)", frac=0.1):
    fitted = lowess(y, x, frac=frac, it=0, delta=0.005 * (np.max(x) - np.min(x)))
    ax.plot(fitted[:, 0], fitted[:, 1], color=ORANGE, lw=2, label=label)


def _binned_means(x, values, edges, weight_stone, min_stones=SPARSE_STONES):
    """Mean of values in each bin of x (the last bin closed), placed at the mean x of its rows.

    Bins with fewer than min_stones stones give NaN, so a plotted line breaks there instead of
    joining across the gap.
    """
    x = np.asarray(x, dtype=float)
    which = np.digitize(x, edges) - 1
    which[x == edges[-1]] = len(edges) - 2
    centres, means = [], []
    for k in range(len(edges) - 1):
        m = which == k
        if weight_stone[m].sum() >= min_stones:
            centres.append(x[m].mean())
            means.append(values[m].mean())
        else:
            centres.append((edges[k] + edges[k + 1]) / 2)
            means.append(np.nan)
    return np.array(centres), np.array(means)


def _measure_edges(name: str, lo: float, hi: float, bins: int) -> np.ndarray:
    """Bin edges: table on its recorded whole numbers, anything else evenly between lo and hi."""
    if name.startswith("table"):
        return np.arange(np.floor(lo) - 0.5, np.ceil(hi) + 0.51, 1.0)
    return np.linspace(lo, hi, bins + 1)


def fig_price(p: Prepared, uni: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, values, name, unit in ((axes[0], p.price, "price", "price ($)"), (axes[1], p.y, "log price", "log price")):
        ax.hist(values, bins=60, color=BLUE, edgecolor=SURFACE, linewidth=0.5)
        u = uni[name]
        fmt = (lambda v: f"{v:,.0f}") if name == "price" else (lambda v: f"{v:.2f}")
        _note(ax, f"skewness {u['skewness']:.2f}\nexcess kurtosis {u['excess kurtosis']:.2f}\nP99 {fmt(u['P99'])}, max {fmt(u['max'])}")
        ax.set_xlabel(unit)
        ax.set_ylabel("listings")
        if name == "price":
            ax.xaxis.set_major_formatter(THOUSANDS)
        ax.set_title(name.capitalize())
    fig.tight_layout()
    return _save(fig, "fig01_price.png")


def fig_measurements(p: Prepared) -> str:
    r = p.rows
    xy_min, xy_max = np.minimum(r["x"], r["y"]), np.maximum(r["x"], r["y"])
    values = {
        "carat": r["carat"],
        "log carat": np.log(r["carat"]),
        "x (mm)": r["x"],
        "y (mm)": r["y"],
        "z (mm)": r["z"],
        "x / y": r["x"] / r["y"],
        "y / z": r["y"] / r["z"],
        "min(x, y) (mm)": xy_min,
        "max(x, y) (mm)": xy_max,
        "lw_ratio = max(x, y) / min(x, y)": xy_max / xy_min,
        "(x + y) / (2z)": (r["x"] + r["y"]) / (2 * r["z"]),
        "carat / (0.0061·x·y·z)": r["carat"] / (CARAT_PER_MM3 * r["x"] * r["y"] * r["z"]),
        "depth (%)": r["depth"],
        "table (%)": r["table"],
    }
    screened = {
        "carat": "carat", "z (mm)": "z", "min(x, y) (mm)": "xy_min", "max(x, y) (mm)": "xy_max",
        "lw_ratio = max(x, y) / min(x, y)": "lw_ratio", "(x + y) / (2z)": "diameter_to_depth",
        "carat / (0.0061·x·y·z)": "carat_to_estimate", "depth (%)": "depth", "table (%)": "table",
    }
    if sorted(screened.values()) != sorted(EXTREME_COLUMNS):
        raise ValueError("figure 2 must show every screened column")
    fig, axes = plt.subplots(4, 4, figsize=(11, 9.6))
    for ax, (name, v) in zip(axes.flat, values.items(), strict=False):
        v = np.asarray(v, dtype=float)
        lo, hi = np.percentile(v, [0.5, 99.5])
        fences = []
        if name in screened:
            c = p.cutoffs.loc[screened[name]]
            fences = [(c["robust_z_low"], c["robust_z_high"], ORANGE), (c["iqr_low"], c["iqr_high"], AQUA)]
            lo = max(min(lo, *(f[0] for f in fences)), v.min())
            hi = min(max(hi, *(f[1] for f in fences)), v.max())
        pad = 0.03 * (hi - lo)
        shown = (v >= lo - pad) & (v <= hi + pad)
        bins = np.arange(0.195, hi + pad + 0.01, 0.01) if name == "carat" else 60
        ax.hist(v[shown], bins=bins, color=BLUE, edgecolor=SURFACE if name != "carat" else BLUE, linewidth=0.3)
        p1, p99 = np.percentile(v, [1, 99])
        ax.axvspan(p1, p99, color=WASH, zorder=0, lw=0)
        for low, high, colour in fences:
            for edge in (low, high):
                if lo - pad <= edge <= hi + pad:
                    ax.axvline(edge, color=colour, lw=1.5)
        hidden = int((~shown).sum())
        if hidden:
            ax.set_xlabel(f"{hidden} listings beyond the axis", fontsize=7, color=MUTED)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(name, fontsize=8.5)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    for ax in axes.flat[len(values):]:
        ax.axis("off")
    legend_ax = axes.flat[len(values)]
    legend_ax.legend(
        handles=[
            Patch(color=BLUE, label="listings (histogram)"),
            Patch(color=WASH, label="central range, P1-P99"),
            Line2D([], [], color=ORANGE, lw=1.5, label="robust z-score cut-off (±3.5)"),
            Line2D([], [], color=AQUA, lw=1.5, label="IQR cut-off (3 × IQR)"),
        ],
        title="Cut-offs on screened columns only",
        title_fontsize=7.5,
        loc="center left",
    )
    fig.suptitle(
        "Size and shape measurements, with the extreme-value cut-offs learned on these rows",
        x=0.01, ha="left", fontsize=10.5, fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, "fig02_measurements.png")


def fig_grades(p: Prepared, counts: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), gridspec_kw={"width_ratios": [5, 7, 8]})
    for k, quality in enumerate(QUALITIES):
        c = counts[counts["quality"] == quality]
        pos = np.arange(len(c))
        ax = axes[0, k]
        ax.bar(pos - 0.2, c["listings"], width=0.38, color=BLUE, label="listings")
        ax.bar(pos + 0.2, c["stones"], width=0.38, color=ORANGE, label="stones")
        ax.set_xticks(pos, _grade_labels(c["grade"]), fontsize=7.5)
        ax.set_title(f"{quality}: counts, worst to best")
        if k == 0:
            ax.set_ylabel("count")
            ax.legend(loc="upper left")
        ax = axes[1, k]
        for q in range(5):
            listings = c[f"Q{q + 1} listings"].to_numpy(float)
            share = listings / listings.sum()
            sparse = c[f"Q{q + 1} stones"].to_numpy(float) < SPARSE_STONES
            ax.plot(pos, share, color=ORDINAL5[q], marker="o", ms=4, mec=SURFACE, mew=1, label=f"Q{q + 1}")
            if sparse.any():
                ax.plot(pos[sparse], share[sparse], lw=0, marker="o", ms=6, mfc=SURFACE, mec=ORDINAL5[q], mew=1.5)
        ax.set_xticks(pos, _grade_labels(c["grade"]), fontsize=7.5)
        ax.set_title(f"{quality}: share by carat quintile")
        if k == 0:
            ax.set_ylabel("share of the quintile's listings")
        if k == 2:
            ax.legend(title="carat quintile", loc="upper right", ncol=1, title_fontsize=7.5)
    fig.tight_layout()
    return _save(fig, "fig03_grades.png")


def fig_price_carat(p: Prepared) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    panels = (
        (p.carat, p.price, "carat", "price ($)", "Price against carat"),
        (np.log(p.carat), p.y, "log carat", "log price", "In logs"),
        (p.carat, p.price / p.carat, "carat", "price per carat ($)", "Price per carat"),
    )
    for ax, (x, y, xl, yl, title) in zip(axes, panels, strict=True):
        _hexbin(ax, x, y)
        _smooth(ax, x, y)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
        if "$" in yl:
            ax.yaxis.set_major_formatter(THOUSANDS)
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, "fig04_price_carat.png")


def fig_grade_price(p: Prepared) -> str:
    quint = carat_quintile(p)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), gridspec_kw={"width_ratios": [5, 7, 8]}, sharey="row")
    for k, quality in enumerate(QUALITIES):
        order = GRADE_ORDERS[quality]
        values = p.rows[quality].to_numpy()
        ax = axes[0, k]
        data = [p.y[values == g] for g in order]
        ax.boxplot(data, widths=0.45, showfliers=False, patch_artist=True, medianprops={"color": BLUE, "lw": 2},
                        boxprops={"facecolor": "#cde2fb", "edgecolor": "#86b6ef"}, whiskerprops={"color": MUTED},
                        capprops={"color": MUTED})
        ax.set_xticks(range(1, len(order) + 1), _grade_labels(order), fontsize=7.5)
        ax.set_title(f"{quality}: all sizes together")
        ax = axes[1, k]
        for q in range(5):
            med, pos = [], []
            for i, g in enumerate(order):
                m = (values == g) & (quint == q)
                if p.base["stone"][m].sum() >= SPARSE_STONES:
                    med.append(np.median(p.y[m]))
                    pos.append(i + 1)
            ax.plot(pos, med, color=ORDINAL5[q], marker="o", ms=4, mec=SURFACE, mew=1, label=f"Q{q + 1}")
        ax.set_xticks(range(1, len(order) + 1), _grade_labels(order), fontsize=7.5)
        ax.set_title(f"{quality}: median by carat quintile")
    axes[0, 0].set_ylabel("log price (box: quartiles)")
    axes[1, 0].set_ylabel("median log price")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles, labels, title="carat quintile", loc="lower center", ncol=5, title_fontsize=7.5)
    return _save(fig, "fig05_grade_price.png")


def fig_volume_depth_table(p: Prepared) -> str:
    r = p.rows
    log_volume = np.log(r["x"] * r["y"] * r["z"]).to_numpy()
    columns = (("log volume (log x·y·z)", log_volume), ("depth (%)", r["depth"].to_numpy()), ("table (%)", r["table"].to_numpy()))
    cut = r["cut"].to_numpy()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for k, (name, v) in enumerate(columns):
        lo, hi = np.percentile(v, [0.5, 99.5])
        m = (v >= lo) & (v <= hi)
        short = name.split(" (")[0]
        clipped = f"{name}; {int((~m).sum())} listings beyond the axis"
        ax = axes[0, k]
        _hexbin(ax, v[m], p.y[m], gridsize=50)
        ax.set_xlabel(clipped)
        ax.set_title(f"Log price against {short}")
        ax = axes[1, k]
        edges = _measure_edges(short, lo, hi, 24)
        for i, grade in enumerate(GRADE_ORDERS["cut"]):
            g = cut == grade
            centres, means = _binned_means(v[g], p.y[g], edges, p.base["stone"][g])
            ax.plot(centres, means, color=ORDINAL5[i], lw=1.8, label=grade)
        ax.set_xlabel(clipped)
        ax.set_title(f"By cut: {short}")
    axes[0, 0].set_ylabel("log price")
    axes[1, 0].set_ylabel("mean log price")
    axes[1, 2].legend(title="cut (bins with 30+ stones)", loc="upper left", bbox_to_anchor=(1.02, 1), title_fontsize=7.5, fontsize=7)
    fig.tight_layout()
    return _save(fig, "fig06_volume_depth_table.png")


def fig_correlations(levels: pd.DataFrame, logs: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, corr, title in ((axes[0], levels, "Before taking logs"), (axes[1], logs, "After taking logs")):
        im = ax.imshow(corr.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
        labels = list(corr.columns)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
        ax.grid(False)
        for i in range(len(labels)):
            for j in range(len(labels)):
                value = corr.iat[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.5, color="#ffffff" if abs(value) > 0.6 else INK)
        ax.set_title(title)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Pearson correlation")
    return _save(fig, "fig07_correlations.png")


def fig_carat_residuals(p: Prepared, fits: dict) -> str:
    lc = np.log(p.carat)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, name, title in ((axes[0], "R0", "R0 residuals: log price on log carat"), (axes[1], "R1", "R1 residuals: adds the square")):
        resid = p.y - p.X[name] @ fits[name]
        _hexbin(ax, lc, resid)
        _smooth(ax, lc, resid)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("log carat")
        ax.set_title(title)
    axes[0].set_ylabel("residual (log points)")
    axes[0].legend(loc="lower left")
    ax = axes[2]
    resid = p.y - p.X["R1"] @ fits["R1"]
    edges = np.round(np.arange(0.295, 2.215, 0.01), 3)
    centres, means = _binned_means(p.carat, resid, edges, p.base["stone"])
    ax.plot(centres, means, color=BLUE, lw=0, marker="o", ms=3.5, mec=SURFACE, mew=0.6)
    for step in (0.5, 1.0, 1.5, 2.0):
        ax.axvline(step, color=MUTED, lw=0.8)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("carat (0.01-carat bins with 30+ stones)")
    ax.set_title("Mean R1 residual near round weights")
    fig.tight_layout()
    return _save(fig, "fig08_carat_residuals.png")


def fig_grade_effects(p: Prepared, results: dict, quintile_slopes: pd.DataFrame, fits: dict) -> str:
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), gridspec_kw={"width_ratios": [6, 5, 7, 8]})
    ax = axes[0]
    for k, quality in enumerate(QUALITIES):
        ax.plot(range(1, 6), quintile_slopes[quality], color=(BLUE, ORANGE, AQUA)[k], marker="o", ms=4, mec=SURFACE, mew=1, label=quality)
    ax.set_xticks(range(1, 6), [f"Q{q}" for q in range(1, 6)])
    ax.set_xlabel("carat quintile")
    ax.set_ylabel("log-price change per grade step")
    ax.set_title("Score slopes by carat quintile")
    ax.legend(loc="best")
    departures = results["departures"]["listing"]
    b3 = fits["R3"]
    position = 3
    for k, quality in enumerate(QUALITIES):
        order = GRADE_ORDERS[quality]
        levels = len(order)
        effects = np.concatenate([[0.0], b3[position : position + levels - 1]])
        position += levels - 1
        line = effects - departures[quality]
        ax = axes[k + 1]
        ax.plot(range(levels), line, color=MUTED, lw=1.5, label="least-squares line through the effects")
        ax.plot(range(levels), effects, color=(BLUE, ORANGE, AQUA)[k], lw=0, marker="o", ms=5, mec=SURFACE, mew=1, label="one-hot effect (R3)")
        ax.set_xticks(range(levels), _grade_labels(order), fontsize=7.5)
        ax.set_title(f"{quality}: one-hot against a line")
        if k == 0:
            ax.set_ylabel("effect against the worst grade (log points)")
            ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    return _save(fig, "fig09_grade_effects.png")


def fig_depth_table(p: Prepared, fits: dict) -> str:
    b4 = fits["R4"]
    resid = p.y - p.X["R4"] @ b4
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    cut = p.rows["cut"].to_numpy()
    for ax, measure in (axes[0], "depth"), (axes[1], "table"):
        i, j = _component_columns(p, measure)
        v = p.rows[measure].to_numpy(float)
        c = v - p.centring[measure]
        component = b4[i] * c + b4[j] * c**2
        lo, hi = np.percentile(v, [1, 99])
        edges = _measure_edges(measure, lo, hi, 30)
        centres, means = _binned_means(v, component + resid, edges, p.base["stone"])
        ax.plot(centres, means, color=BLUE, lw=0, marker="o", ms=4, mec=SURFACE, mew=1, label="binned partial residual")
        grid = np.linspace(lo, hi, 200)
        gc = grid - p.centring[measure]
        ax.plot(grid, b4[i] * gc + b4[j] * gc**2, color=ORANGE, lw=2, label="R4 component")
        ax.axvspan(p.fixed[f"{measure}_p5"], p.fixed[f"{measure}_p95"], color=WASH, zorder=0, lw=0, label="P5–P95")
        ax.set_xlabel(f"{measure} (%; bins with 30+ stones)")
        ax.set_title(f"{measure.capitalize()}: component plus residual")
    axes[0].set_ylabel("log points")
    ax = axes[2]
    v = p.rows["table"].to_numpy(float)
    c = v - p.centring["table"]
    i, j = _component_columns(p, "table")
    k_interaction = p.columns["R4"].index("table_x_cut")
    partial = b4[i] * c + b4[j] * c**2 + b4[k_interaction] * p.X["R4"][:, k_interaction] + resid
    lo, hi = np.percentile(v, [1, 99])
    edges = _measure_edges("table", lo, hi, 20)
    for k, grade in enumerate(GRADE_ORDERS["cut"]):
        g = cut == grade
        centres, means = _binned_means(v[g], partial[g], edges, p.base["stone"][g])
        ax.plot(centres, means, color=ORDINAL5[k], lw=1.8, label=grade)
    ax.set_xlabel("table (%; bins with 30+ stones)")
    ax.set_title("Table partial residual by cut")
    ax.legend(title="cut", fontsize=7, title_fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.05, 0), ncol=3, fontsize=7.5)
    return _save(fig, "fig10_depth_table.png")


def fig_spread(p: Prepared, fits: dict, duan: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    spreads = {}
    for ax, name, target, title, unit in (
        (axes[0], "L", p.price, "L: price in dollars", "residual ($)"),
        (axes[1], "R2", p.y, "R2: log price", "residual (log points)"),
    ):
        fitted = p.X[name] @ fits[name]
        resid = target - fitted
        _hexbin(ax, fitted, resid)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("fitted price ($)" if name == "L" else "fitted log price")
        ax.set_ylabel(unit)
        ax.set_title(title)
        if name == "L":
            ax.xaxis.set_major_formatter(THOUSANDS)
            ax.yaxis.set_major_formatter(THOUSANDS)
        spreads[name] = decile_spread(fitted, resid, p.base["listing"])
    ax = axes[2]
    ax.axhspan(LOG_SPREAD_BAND[0], LOG_SPREAD_BAND[1], color=WASH, zorder=0, lw=0, label="H5 logs band (2/3 to 3/2)")
    ax.axhline(DOLLAR_SPREAD_RATIO, color=MUTED, lw=1, label="H5 dollars threshold (3)")
    for name, colour, label in (("L", BLUE, "dollars (L)"), ("R2", ORANGE, "logs (R2)")):
        ax.plot(range(1, 11), spreads[name] / spreads[name][0], color=colour, marker="o", ms=4, mec=SURFACE, mew=1, label=label)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 3, 6])
    ax.yaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("decile of fitted value")
    ax.set_ylabel("residual SD relative to decile 1 (log scale)")
    ax.set_title("Spread by fitted decile")
    ax.legend(loc="upper left", fontsize=7)
    ax = axes[3]
    d = duan[duan["quintile"] != "all"]
    ax.bar(range(5), d["Duan factor"] - 1, bottom=1, width=0.5, color=BLUE)
    ax.axhline(1, color=INK2, lw=0.8, label="1: no correction")
    ax.axhline(float(duan.loc[duan["quintile"] == "all", "Duan factor"].iloc[0]), color=ORANGE, lw=1.5, label="all rows")
    ax.set_xticks(range(5), d["quintile"])
    ax.set_xlabel("carat quintile")
    ax.set_ylabel("mean of exp(R4 residual); bars from 1")
    ax.set_title("Duan smearing factor")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return _save(fig, "fig11_spread.png")


def fig_shape(p: Prepared, fits: dict, stone_pairs: dict) -> str:
    resid = p.y - p.X["R4"] @ fits["R4"]
    r = p.rows
    lw = (np.maximum(r["x"], r["y"]) / np.minimum(r["x"], r["y"])).to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    ax = axes[0]
    edges = np.linspace(1.0, np.percentile(lw, 99.5), 13)
    centres, means = _binned_means(lw, resid, edges, p.base["stone"])
    ax.plot(centres, means, color=BLUE, marker="o", ms=4, mec=SURFACE, mew=1)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvspan(p.fixed["lw_p1"], p.fixed["lw_p99"], color=WASH, zorder=0, lw=0)
    ax.set_xlabel("lw_ratio (bins with 30+ stones; shaded P1-P99)")
    ax.set_ylabel("mean R4 residual")
    ax.set_title("Residual price against out-of-roundness")
    ax = axes[1]
    order = np.where(r["x"] > r["y"], "x > y", "x ≤ y")
    labels = ["x ≤ y", "x > y"]
    means = [resid[order == k].mean() for k in labels]
    ax.plot(range(2), means, lw=0, marker="o", color=BLUE, ms=7, mec=SURFACE, mew=1)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlim(-0.6, 1.6)
    stones = [p.base["stone"][order == k].sum() for k in labels]
    ax.set_xticks(range(2), [f"{k}\n{(order == k).sum():,} listings ({w:,.0f} stones)" for k, w in zip(labels, stones)])
    ax.set_ylabel("mean R4 residual")
    ax.set_title("Residual price by which diameter is larger")
    ax = axes[2]
    gaps, same_cut = stone_pairs["gaps"], stone_pairs["same_cut"]
    bins = np.arange(0, 0.3001, 0.005)
    beyond = int((gaps > bins[-1]).sum())
    ax.hist(gaps[same_cut], bins=bins, histtype="step", color=BLUE, lw=2, label="same cut")
    ax.hist(gaps[~same_cut], bins=bins, histtype="step", color=ORANGE, lw=2, label="different cut")
    ax.set_xlabel(f"|log-price gap| between two listings of a stone (0.005 bins; {beyond} pairs beyond 0.3)")
    ax.set_ylabel("pairs")
    ax.set_title("Price differences within a stone")
    ax.legend(loc="upper center")
    fig.tight_layout()
    return _save(fig, "fig12_shape_and_listings.png")


# ----------------------------------------------------------------------------------------------
# Report

CLAIMS = {
    "H1": "Price rises faster than carat, and the log-log curve bends",
    "H2": "The size measures nearly duplicate each other",
    "H3a-cut": "The cut premium changes with size",
    "H3a-color": "The color premium changes with size",
    "H3a-clarity": "The clarity premium changes with size",
    "H3b-cut": "Cut grade steps are unevenly spaced",
    "H3b-color": "Color grade steps are unevenly spaced",
    "H3b-clarity": "Clarity grade steps are unevenly spaced",
    "H4-depth": "Depth has a price peak inside its central range",
    "H4-table": "Table has a price peak inside its central range",
    "H5": "Residual spread grows with price in dollars and is roughly even in logs",
    "H6": "The table effect depends on cut",
    "H7": "Out-of-roundness is associated with residual price; which of x and y is larger is not",
    "H8": "A stone's listings share unexplained price",
}
# What each verdict feeds, fixed with the rules: the exploration adopts nothing (eda_hypotheses.md section 7).
NEXT = {
    "H1": "Terms 1-2 stay candidates; variant V1 (cubic) is compared in guide section 9.",
    "H2": "Expected collinearity: the VIF and condition-number checks (guide section 10.4) and the regularised models handle it; no term is dropped for it.",
    "H3a": "Terms 15-17 stay candidates; selection in guide section 9 decides.",
    "H3b": "The one-hot benchmark (plan section 6) is compared with the scores in guide section 9.",
    "H4": "Terms 5-8 stay candidates; selection decides.",
    "H5": "The log target stays as planned, with the dollar model as a benchmark (plan section 4).",
    "H6": "Term 18 stays a candidate; selection decides.",
    "H7": "Term 4 stays a candidate; selection decides.",
    "H8": "Standard errors stay clustered by stone, with HC3 beside them (plan sections 7 and 10).",
}


def _t(headers: list[str], rows: list[list], align: str = "") -> list[str]:
    align = align or "l" + "r" * (len(headers) - 1)
    marks = {"l": "---", "r": "---:", "c": ":---:"}
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(marks[a] for a in align) + " |"]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return out + [""]


def _num(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.{digits}f}".replace("-", "−")


def _threshold_text(part: Part) -> str:
    t = part.threshold
    return {
        "ge": lambda: f"≥ {round(t, 4):g}",
        "abs_ge": lambda: f"\\|S\\| ≥ {t:g}",
        "abs_lt": lambda: f"\\|S\\| < {t:g}",
        "band": lambda: f"{t[0]:.3g} to {t[1]:.3g}",
        "two": lambda: f"≥ {t[0]:g} (ruled out < {t[1]:g})",
    }[part.kind]()


def _figure(lines: list[str], path: str, caption: str) -> None:
    lines += [f"![{caption}]({path})", "", f"*{caption}*", ""]


def write_report(ctx: dict) -> str:
    p, parts, final = ctx["p"], ctx["parts"], ctx["final"]
    r = p.rows
    multi = p.listings > 1
    lines = [
        "# Exploration of the model-choice sample",
        "",
        "Generated by `venv/bin/python -m src.eda`; do not edit by hand. Guide section 5. The rules — hypotheses, "
        "statistics, thresholds, bootstrap and verdicts — were fixed before this module existed, in "
        "[eda_hypotheses.md](eda_hypotheses.md), and every statistic and verdict here follows them unchanged; section 7 lists "
        "what changed in the report after its first run. Every verdict is exploratory: these rows also serve model choice, so "
        "nothing here is a test and no p-value is computed. Only model-choice rows are read.",
        "",
        f"Environment: Python {platform.python_version()}, pandas {pd.__version__}, NumPy {np.__version__}, "
        f"SciPy {scipy.__version__}, statsmodels {statsmodels.__version__}, Matplotlib {matplotlib.__version__}.",
        "",
        "## Verdicts",
        "",
    ]
    summary = []
    for row in final.to_dict("records"):
        first = next(part for part in PARTS if part.hypothesis == row["hypothesis"])
        summary.append(
            [row["hypothesis"], CLAIMS[row["hypothesis"]], f"**{row['verdict']}**", row["listing view"], row["stone view"] or "–", first.bears_on]
        )
    lines += _t(["", "Hypothesis", "Verdict", "Listing view", "Stone view", "Bears on"], summary, "llllll")
    lines += [
        "A verdict is consistent when the 95% interval lies inside the region the hypothesis predicts, not consistent "
        "when it lies inside the region it rules out, and inconclusive otherwise; both views must agree "
        "([rules](eda_hypotheses.md), section 3). Section 4 gives every statistic.",
        "",
        "## 1. Rows",
        "",
    ]
    lines += _t(
        ["Item", "Value"],
        [
            ["Rows", f"model-choice sample, cleaning version main: {len(r):,} listings"],
            ["Stones (`group_id`s)", f"{p.n_stones:,}; {int((np.bincount(p.stone) > 1).sum()):,} listed 2 to {int(p.listings.max())} times, in {int(multi.sum()):,} rows"],
            ["Views", "listing view (each listing weighs 1) and stone view (each listing weighs 1/m, m = its stone's listings)"],
            ["Intervals", f"{DRAWS} bootstrap resamples of stones, `numpy.random.default_rng({BOOTSTRAP_SEED})`, 2.5th-97.5th percentiles; descriptive"],
            ["Reference fits", "R0-R5 and L as in the rules, section 2"],
        ],
        "ll",
    )

    # 5.1
    uni = ctx["univariate"]
    lines += ["## 2. One variable at a time (guide 5.1)", ""]
    _figure(lines, ctx["figures"]["price"], "Figure 1. Price and log price")
    lines += _t(
        ["Statistic", "price ($)", "log price"],
        [[k, _num(uni.loc[k, "price"], 2 if k in ("skewness", "excess kurtosis") else 0), _num(uni.loc[k, "log price"], 3)] for k in uni.index],
    )
    gap_low, gap_high = ctx["price_gap"]
    lines += [
        f"No listing is priced from ${gap_low:,.0f} to ${gap_high:,.0f} (log price {math.log(gap_low):.2f} to "
        f"{math.log(gap_high):.2f}), the widest gap between neighbouring prices below $5,000. It shows as a near-empty bin "
        "in Figure 1 and a pale stripe in Figure 6.",
        "",
    ]
    _figure(lines, ctx["figures"]["measurements"], "Figure 2. Size and shape measurements, with the extreme-value cut-offs on the nine screened columns")
    cc = ctx["common_carats"]
    big = {t: (int((p.carat >= t).sum()), len(np.unique(p.stone[p.carat >= t]))) for t in (2, 3)}
    lines += [
        "Most common carat values, as shares of listings and of stones: "
        + ", ".join(f"{c:.2f} ({100 * s:.1f}%, {100 * st:.1f}%)" for c, s, st in zip(cc["carat"], cc["share"], cc["stone share"]))
        + f". 2 carats or more: {big[2][0]:,} listings of {big[2][1]:,} stones; 3 carats or more: {big[3][0]:,} listings "
        f"of {big[3][1]:,} stones.",
        "",
        "Extreme-value cut-offs learned on these rows (`fit_extreme_cutoffs()`; saved in "
        "[model_choice_constants.json](model_choice_constants.json)) and the rows they flag:",
        "",
    ]
    fl = ctx["flags"]
    co = p.cutoffs
    lines += _t(
        ["Column", "Robust z low", "Robust z high", "IQR low", "IQR high", "Flagged (robust z)", "Flagged (IQR)", "Flagged (either)"],
        [
            [f"`{c}`", _num(co.loc[c, "robust_z_low"], 4), _num(co.loc[c, "robust_z_high"], 4), _num(co.loc[c, "iqr_low"], 4), _num(co.loc[c, "iqr_high"], 4),
             fl["screen"].loc[c, "robust z"], fl["screen"].loc[c, "IQR"], fl["screen"].loc[c, "either"]]
            for c in EXTREME_COLUMNS
        ],
    )
    excluded = fl["excluded"]
    lines += [
        f"{fl['screened_rows']:,} rows ({100 * fl['screened_rows'] / len(r):.1f}%) are flagged by at least one cut-off. They stay in "
        "every fit and go to the influence analysis (guide section 10.5).",
        "",
        f"Other flags among these rows: depth_mismatch {fl['other_flags']['depth_mismatch']}, exact_duplicate "
        f"{fl['other_flags']['exact_duplicate']}, near_duplicate {fl['other_flags']['near_duplicate']:,}. "
        f"Of the 39 rows the main version excludes, {len(excluded)} are in the model-choice sample: "
        + (", ".join(f"{i} ({reason})" for i, reason in excluded["reasons"].items()) or "none")
        + ". The rest are in other samples and appear only in [data_audit.md](data_audit.md).",
        "",
    ]
    hc = fl["half_carat"]
    lines += [
        f"Of the six half-carat rows (plan section 10), {len(hc)} {'is' if len(hc) == 1 else 'are'} in the model-choice sample"
        + (": " + "; ".join(f"{i}, carat ÷ estimate {row.carat_to_estimate:.3f}, {'flagged' if row.flagged else 'not flagged'}" for i, row in hc.iterrows()) if len(hc) else "")
        + f". The other {fl['half_carat_elsewhere']} are in other samples.",
        "",
    ]
    _figure(lines, ctx["figures"]["grades"], "Figure 3. Grade counts, worst to best, and grade shares within carat quintiles (hollow markers: cells under 30 stones)")
    gc = ctx["grade_counts"]
    qedges = [p.fixed[f"carat_q{q}"] for q in (20, 40, 60, 80)]
    lines += [
        "Carat quintiles: Q1 ≤ " + f"{qedges[0]:.2f} < Q2 ≤ {qedges[1]:.2f} < Q3 ≤ {qedges[2]:.2f} < Q4 ≤ {qedges[3]:.2f} < Q5. "
        "Listings by grade and quintile, with stones in brackets; cells under 30 stones are marked †.",
        "",
    ]
    grade_rows = []
    for row in gc.to_dict("records"):
        cells = []
        for q in range(1, 6):
            listings, stones_ = row[f"Q{q} listings"], row[f"Q{q} stones"]
            cells.append(f"{listings:,} ({stones_:,.0f}){' †' if stones_ < SPARSE_STONES else ''}")
        grade_rows.append([f"{row['quality']} {row['grade']}", f"{row['listings']:,}", f"{row['stones']:,.0f}", *cells])
    lines += _t(["Grade", "Listings", "Stones", "Q1", "Q2", "Q3", "Q4", "Q5"], grade_rows)

    # 5.2
    lines += ["## 3. Two variables at a time (guide 5.2)", ""]
    _figure(lines, ctx["figures"]["price_carat"], "Figure 4. Price against carat, in dollars and in logs, and price per carat. The orange curve is a LOWESS smooth, a visual aid only; shading counts listings per hexagon on a log scale, each panel scaled to its own maximum")
    _figure(lines, ctx["figures"]["grade_price"], "Figure 5. Log price by grade: all sizes together (top; whiskers reach 1.5 × IQR and points beyond them are not drawn) and the median by carat quintile (bottom; cells under 30 stones omitted)")
    _figure(lines, ctx["figures"]["volume_depth_table"], "Figure 6. Log price against log volume, depth and table (shading as in Figure 4), and below, binned mean log price by cut grade")
    _figure(lines, ctx["figures"]["correlations"], "Figure 7. Correlations before and after taking logs")
    logs = ctx["corr_logs"]
    lines += [
        f"Correlation of log carat with log volume in these rows: {logs.loc['log carat', 'log x·y·z']:.4f} "
        "(plan section 5 reported 0.999 on all modelling rows).",
        "",
    ]

    # 5.3
    lines += ["## 4. Hypotheses (guide 5.3)", ""]
    _figure(lines, ctx["figures"]["carat_residuals"], "Figure 8. H1: residuals of R0 and R1 against log carat (shading as in Figure 4), and the mean R1 residual by 0.01-carat bin around the round weights")
    lines += ["Every statistic, by view (estimate and 95% bootstrap interval):", ""]
    part_rows = []
    lookup = {part.key: part for part in PARTS}
    for row in parts.to_dict("records"):
        part = lookup[row["key"]]
        part_rows.append(
            [row["hypothesis"], row["part"], part.statistic, row["view"], _num(row["estimate"], part.digits),
             f"{_num(row['low'], part.digits)} to {_num(row['high'], part.digits)}", _threshold_text(part), row["verdict"]]
        )
    lines += _t(["", "Part", "Statistic", "View", "Estimate", "95% interval", "Predicted", "Verdict"], part_rows, "llllrrll")

    est, iv = ctx["results"]["estimates"], ctx["results"]["intervals"]
    lines += [
        "**H2 detail.** VIFs of the 18 score-model columns, and of the size measures in levels as the guide asks "
        "(no hypothesis rests on the second table):",
        "",
    ]
    tv = ctx["term_vifs"]
    lines += _t(["Column", "Listing view", "Stone view"], [[f"`{c}`", _num(tv.loc[c, "listing"], 1), _num(tv.loc[c, "stone"], 1)] for c in tv.index])
    sv = ctx["size_vifs"]
    lines += _t(["Size measure", "VIF"], [[c, _num(v, 1)] for c, v in sv.items()])

    _figure(lines, ctx["figures"]["grade_effects"], "Figure 9. H3: score slopes by carat quintile (listing view), and R3's one-hot grade effects against the least-squares line through them")
    qs = ctx["quintile_slopes"]
    lines += ["Score slope (log points per grade step) from R5 fitted within each carat quintile, listing view (Figure 9, left):", ""]
    lines += _t(["Quality", *[f"Q{q}" for q in range(1, 6)]], [[q, *[_num(v, 4) for v in qs[q]]] for q in QUALITIES])
    gstar = ctx["results"]["gstar"]
    lines += [
        "The H3b grade g* with the largest departure from the line: "
        + "; ".join(f"{q} {GRADE_ORDERS[q][gstar['listing'][q]]} (listing view), {GRADE_ORDERS[q][gstar['stone'][q]]} (stone view)" for q in QUALITIES)
        + ".",
        "",
    ]
    _figure(lines, ctx["figures"]["depth_table"], "Figure 10. H4 and H6: depth and table components of R4 with binned partial residuals (table binned on its recorded whole numbers), and the table partial residual by cut, including R4's table × cut term")

    def side(key: str) -> str:
        return "; ".join(
            f"{_num(est[v][key], 4)} ({_num(iv[v].loc[key, 'low'], 4)} to {_num(iv[v].loc[key, 'high'], 4)}) in the {v} view" for v in VIEWS
        )

    lines += [
        f"**H4 without the rows the extreme-value screen flags** (outside the verdict): depth {side('h4_depth_no_extremes')}; "
        f"table {side('h4_table_no_extremes')}.",
        "",
    ]
    _figure(lines, ctx["figures"]["spread"], "Figure 11. H5: residuals against fitted values in dollars and in logs (shading as in Figure 4), residual spread by fitted decile relative to decile 1 (log scale), and Duan's smearing factor by carat quintile")
    duan = ctx["duan"]
    lines += _t(["Carat quintile", "Listings", "Duan factor (R4)"], [[d["quintile"], f"{d['listings']:,}", _num(d["Duan factor"], 4)] for d in duan.to_dict("records")])
    _figure(lines, ctx["figures"]["shape"], "Figure 12. H7 and H8: mean R4 residual against lw_ratio and by which diameter is larger (S_b's interval is in the table above), and log-price gaps between listings of the same stone")
    lines += [
        f"**H7 S_a with `lw_ratio` not winsorised** (outside the verdict): {side('h7_roundness_raw')}.",
        "",
    ]
    sp = ctx["stone_pairs"]["pairs"]
    lines += [
        "**H8 detail.** Log-price gaps between two listings of the same stone (each pair once):",
        "",
    ]
    lines += _t(
        ["Pairs", "Count", "Median gap", "Mean gap", "Share above δ"],
        [
            [label, f"{row['pairs']:,}", _num(row["median |gap|"], 4), _num(row["mean |gap|"], 4), f"{100 * row['share above delta']:.1f}%"]
            for label, row in sp.to_dict("index").items()
        ],
    )
    se = ctx["se_ratios"]
    lines += [
        "Cluster-robust (by stone) over HC3 standard errors for R4's coefficients (outside the verdict; the coefficients and "
        "standard errors themselves are in `outputs/eda/se_ratios.csv`):",
        "",
    ]
    lines += _t(["Column", "Ratio"], [[f"`{c}`", _num(s["ratio"], 3)] for c, s in se.to_dict("index").items()])

    lines += ["## 5. What the verdicts feed", "", "Fixed with the rules: the exploration adopts nothing, so each verdict informs the step named here.", ""]
    rows_next = [[row["hypothesis"], row["verdict"], NEXT[row["hypothesis"].split("-")[0]]] for row in final.to_dict("records")]
    lines += _t(["", "Verdict", "Next"], rows_next, "lll")

    tiers, treatments, ceiling = ctx["listing_tiers"], ctx["copy_treatments"], ctx["price_ceiling"]
    better, differs = tiers["better_cut"]
    lines += [
        "## 6. Post-hoc observations",
        "",
        "Added after the first run to describe two patterns the figures showed. They are descriptive, carry no verdict, "
        "and change no rule or term; the price tiers and carat bands below were chosen after seeing the data. Any change "
        "they lead to goes in DECISIONS.md (plan section 9).",
        "",
        f"**Repeat listings are copies priced at fixed ratios.** Of the {tiers['pairs']:,} stones listed exactly twice, "
        f"{tiers['ties']} have two equal prices and {tiers['same_order']} have x and y in the same order in both listings. "
        f"For the other {tiers['usable']:,}, whose listings record x and y the other way round, the ratio of the dearer "
        "price to the cheaper one, by the cheaper listing's price:",
        "",
    ]
    lines += _t(
        ["Cheaper listing", "Size", "Stones", "Median ratio", "Ratio, 5th–95th percentile", "Dearer has x > y", "Cut differs", "Dearer has the better cut"],
        [
            [r["cheaper listing's price"], r["size"], f"{r['stones']:,}", _num(r["median ratio"], 4),
             f"{_num(r['ratio P5'], 4)} to {_num(r['ratio P95'], 4)}", f"{100 * r['dearer has x > y']:.0f}%",
             f"{100 * r['cut differs']:.0f}%", "–" if math.isnan(r["dearer has the better cut"]) else f"{100 * r['dearer has the better cut']:.0f}%"]
            for r in tiers["table"].to_dict("records")
        ],
        "llrrrrrr",
    )
    lines += [
        "Within a tier the ratio barely varies, so the second listing looks like a copy of the first with its price "
        "multiplied by a fixed factor rather than an independent price. The dearer copy is usually the one recorded with "
        "x larger than y, though not in every tier, and where the two cut grades differ it carries the better grade in "
        f"{better:,} of {differs:,} stones. Post hoc, this likely accounts for the large x > y coefficient in H7's listing "
        "view; it does not change H7's verdict. Repeat listings move other statistics too, and the stone view, which keeps "
        "both copies at half weight, does not remove them. Listing-view point estimates under four ways of treating the "
        "copies:",
        "",
    ]
    lines += _t(
        ["Rows used", "Listings", "H1 S2", "H3a-cut S", "H3b-cut S", "H7 S_a", "H7 S_b"],
        [
            [r["rows"], f"{r['listings']:,}", _num(r["h1_bend"], 4), _num(r["h3a_cut"], 4), _num(r["h3b_cut"], 4),
             _num(r["h7_roundness"], 4), _num(r["h7_order"], 4)]
            for r in treatments.to_dict("records")
        ],
        "lrrrrrr",
    )
    density = ", ".join(f"{count}" for _, count in ceiling["density"])
    at_max = "one listing is" if ceiling["at_max"] == 1 else f"{ceiling['at_max']} listings are"
    lines += [
        "**Prices end at the data's maximum.** By carat band:",
        "",
    ]
    lines += _t(
        ["Carat", "Listings", "Priced $15,000 or more", "Max price ($)", "Mean R0 residual", "Mean R4 residual"],
        [
            [r["carat band"], f"{r['listings']:,}", f"{100 * r['share priced $15,000 or more']:.1f}%", _num(r["max price"], 0),
             _num(r["mean R0 residual"], 3), _num(r["mean R4 residual"], 3)]
            for r in ceiling["table"].to_dict("records")
        ],
    )
    lines += [
        f"Listings of 1.5 carats or more number {density} in successive $500 bands from $12,000 upward. They barely thin "
        f"out towards the top, then stop at ${ceiling['max']:,.0f}; {at_max} priced exactly there. If the source left "
        "out dearer stones, a large stone appears only when it is priced below that, which would explain why residuals "
        "fall with carat at the top (Figure 8). Grade composition among large stones, or genuine curvature in carat, could "
        f"contribute too; the {ceiling['very_large']} listings of 2.5 carats or more are too few to tell these apart. Fits "
        "for the largest stones may be biased, so their errors need reporting on their own.",
        "",
        "## 7. Changes after the first run",
        "",
        "No statistic or verdict changed. What changed in the report, each with its reason:",
        "",
    ]
    lines += [f"- {d}" for d in DEVIATIONS]
    lines += [
        "",
        "## 8. Files",
        "",
        f"- Figures: `reports/figures/eda/` ({len(ctx['figures'])} PNG files).",
        "- Constants learned on these rows: [model_choice_constants.json](model_choice_constants.json).",
        "- Working tables, including all 500 bootstrap values of every statistic: `outputs/eda/` (not committed).",
    ]
    return "\n".join(lines) + "\n"


def write_constants(p: Prepared) -> dict:
    co = p.cutoffs
    return {
        "source": f"model-choice sample, cleaning version main, {len(p.rows)} rows; written by src/eda.py",
        "extreme_cutoffs": {c: {k: float(co.loc[c, k]) for k in co.columns} for c in co.index},
        "carat_quintile_edges": [p.fixed[f"carat_q{q}"] for q in (20, 40, 60, 80)],
        "price_decile_edges": [float(np.percentile(p.price, q)) for q in range(10, 100, 10)],
        "price_decile_rule": "decile 1 is price <= edge 1; decile k is edge k-1 < price <= edge k; decile 10 is price > edge 9",
        "fixed_points": p.fixed,
    }


def check_rules() -> None:
    """Raise if reports/eda_hypotheses.md differs from the rules committed before the first run."""
    import hashlib

    digest = hashlib.sha256(EDA_HYPOTHESES.read_bytes()).hexdigest()
    if digest != EDA_HYPOTHESES_SHA256:
        raise ValueError(
            f"{EDA_HYPOTHESES.name} has SHA-256 {digest}, not the committed rules ({EDA_HYPOTHESES_SHA256}). "
            "The rules are fixed; record any change as a deviation in DEVIATIONS instead."
        )


def main() -> None:
    check_rules()
    _style()
    rows = load_model_choice("main")
    every = load_model_choice(None)
    samples = load_samples()
    model_choice = set(samples.index[samples["sample"] == "model_choice"])
    if not (set(rows.index) <= model_choice and set(every.index) <= model_choice):
        raise ValueError("a row outside the model-choice sample was loaded")

    p = prepare(rows)
    results = run_hypotheses(p)
    parts, final = verdict_table(results)
    fits = {name: wls(p.X[name], p.y, p.base["listing"]) for name in ("R0", "R1", "R2", "R3", "R4")}
    fits["L"] = wls(p.X["L"], p.price, p.base["listing"])
    quint = carat_quintile(p)
    quintile_slopes = {}
    for k, quality in enumerate(QUALITIES):
        quintile_slopes[quality] = [wls(p.X["R5"][quint == q], p.y[quint == q], p.base["listing"][quint == q])[3 + k] for q in range(5)]

    uni = univariate(p)
    counts = grade_counts(p)
    corr_levels, corr_logs = correlation_matrices(p)
    stone_pairs = within_stone(p)
    duan = duan_by_quintile(p)
    flags = flagged_tables(p, every)
    printed = set(flags["excluded"].index) | set(flags["half_carat"].index)
    if not printed <= model_choice:
        raise ValueError("the report would name a row outside the model-choice sample")

    figures = {
        "price": fig_price(p, uni),
        "measurements": fig_measurements(p),
        "grades": fig_grades(p, counts),
        "price_carat": fig_price_carat(p),
        "grade_price": fig_grade_price(p),
        "volume_depth_table": fig_volume_depth_table(p),
        "correlations": fig_correlations(corr_levels, corr_logs),
        "carat_residuals": fig_carat_residuals(p, fits),
        "grade_effects": fig_grade_effects(p, results, pd.DataFrame(quintile_slopes), fits),
        "depth_table": fig_depth_table(p, fits),
        "spread": fig_spread(p, fits, duan),
        "shape": fig_shape(p, fits, stone_pairs),
    }
    ctx = {
        "p": p, "parts": parts, "final": final, "results": results, "univariate": uni, "common_carats": common_carats(p),
        "flags": flags, "grade_counts": counts, "corr_logs": corr_logs, "term_vifs": term_vifs(p), "size_vifs": size_vifs(p),
        "quintile_slopes": quintile_slopes, "duan": duan, "stone_pairs": stone_pairs, "se_ratios": se_ratios(p), "figures": figures,
        "listing_tiers": repeat_listing_tiers(p), "copy_treatments": copy_treatments(p, results),
        "price_ceiling": price_ceiling(p, fits), "price_gap": largest_price_gap(p),
    }
    EDA_REPORT.write_text(write_report(ctx), encoding="utf-8", newline="\n")
    EDA_CONSTANTS.write_text(json.dumps(write_constants(p), indent=2) + "\n", encoding="utf-8", newline="\n")
    EDA_OUTPUTS.mkdir(parents=True, exist_ok=True)
    for view in VIEWS:
        results["draws"][view].to_csv(EDA_OUTPUTS / f"bootstrap_{view}.csv", index_label="draw", lineterminator="\n")
    parts.to_csv(EDA_OUTPUTS / "verdict_parts.csv", index=False, lineterminator="\n")
    ctx["se_ratios"].to_csv(EDA_OUTPUTS / "se_ratios.csv", lineterminator="\n")
    counts.to_csv(EDA_OUTPUTS / "grade_counts.csv", index=False, lineterminator="\n")

    width = max(len(h) for h in final["hypothesis"])
    for row in final.to_dict("records"):
        print(f"{row['hypothesis']:<{width}}  {row['verdict']}")
    shown = lambda path: path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path  # noqa: E731
    print(f"Wrote {shown(EDA_REPORT)}, {len(figures)} figures and {shown(EDA_CONSTANTS)}")


if __name__ == "__main__":
    main()
