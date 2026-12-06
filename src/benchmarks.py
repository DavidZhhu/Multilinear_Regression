"""Fixed OLS benchmark ladder on the committed model-choice folds (guide section 8)."""

import json
from math import inf

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import median_absolute_error, r2_score, root_mean_squared_error

from src.clean import FLAGS, fit_extreme_cutoffs, flag_extremes
from src.config import BENCHMARK_OUTPUTS, BENCHMARK_REPORT, CARAT_BANDS, EDA_CONSTANTS, PROJECT_ROOT
from src.data import GRADE_ORDERS, load_cv_folds, load_model_choice
from src.split import N_FOLDS, N_REPEATS, fold_columns
from src.terms import CANDIDATE_TERMS, missing_parents
from src.validation import ModelChoiceCV, dollar_metrics, price_pipeline

CARAT = ("log_carat_c",)
CARAT_QUALITY = (*CARAT, "cut_c", "color_c", "clarity_c")
CURVED = tuple(t.name for t in CANDIDATE_TERMS if t.block in {"carat", *GRADE_ORDERS})
DIMENSIONS = tuple(t.name for t in CANDIDATE_TERMS if len(t.parents) < 2)
FULL = tuple(t.name for t in CANDIDATE_TERMS)
CONSTANTS = {"Training mean": "mean", "Training median": "median"}

# Model name, terms, target. A constant model has no terms and predicts directly in dollars.
MODELS = (
    *((name, (), False) for name in CONSTANTS),
    ("Carat-only OLS (dollars)", CARAT, False),
    ("Carat-only OLS (log)", CARAT, True),
    ("Carat plus quality", CARAT_QUALITY, True),
    ("Curved carat plus quality", CURVED, True),
    ("Carat, quality and dimensions", DIMENSIONS, True),
    ("Full candidate OLS", FULL, True),
)
PAIRED_STEPS = (
    ("Linear quality", 3, 4),
    ("Curvature", 4, 5),
    ("Dimensions", 5, 6),
    ("Interactions", 6, 7),
    ("All additions", 3, 7),
)


def _fold_diagnostics(model, train_x, train_y, actual, predicted) -> dict:
    train_predicted = model.predict(train_x)
    training = dollar_metrics(train_y, train_predicted)
    positive = predicted > 0
    diagnostics = {
        "train_rmse": training["rmse"],
        "train_mae": training["mae"],
        "rmse_gap": root_mean_squared_error(actual, predicted) - training["rmse"],
        "mae_gap": np.abs(actual.to_numpy() - predicted).mean() - training["mae"],
        "median_ae": median_absolute_error(actual, predicted),
        "log_rmse": root_mean_squared_error(np.log(actual), np.log(predicted)) if positive.all() else np.nan,
        "nonpositive_predictions": int((~positive).sum()),
        "train_adjusted_r2": np.nan,
    }
    if not isinstance(model, DummyRegressor):
        fitted = model.named_steps["price"]
        actual_fit_scale, predicted_fit_scale = train_y, train_predicted
        if fitted.log_price:
            actual_fit_scale = np.log(train_y)
            predicted_fit_scale = np.log(train_predicted / fitted.smearing_)
        train_r2 = r2_score(actual_fit_scale, predicted_fit_scale)
        n, rank = len(train_y), fitted.regressor_.rank_
        diagnostics["train_adjusted_r2"] = 1 - (1 - train_r2) * (n - 1) / (n - rank - 1)
    return diagnostics


def _validation_groups(predictions: pd.DataFrame) -> pd.DataFrame:
    """Define reporting groups, with extreme cut-offs learned from each training split."""
    rows = load_model_choice()
    membership = load_cv_folds().loc[rows.index, fold_columns()]
    flags = []
    for repeat, column in enumerate(membership):
        for fold in range(N_FOLDS):
            validation = membership[column] == fold
            cutoffs = fit_extreme_cutoffs(rows.loc[~validation])
            extreme = flag_extremes(rows.loc[validation], cutoffs)["extreme_any"]
            flags.append(extreme.rename_axis("row_id").reset_index().assign(repeat=repeat, fold=fold))
    keys = ["repeat", "fold", "row_id"]
    aligned = predictions[keys].merge(pd.concat(flags), on=keys, how="left", validate="one_to_one")
    if aligned["extreme_any"].isna().any():
        raise ValueError("a validation listing lacks its training-fold extreme flag")
    details = rows.loc[predictions["row_id"]].reset_index(drop=True)
    groups = details[list(GRADE_ORDERS)].copy()
    constants = json.loads(EDA_CONSTANTS.read_text(encoding="utf-8"))
    groups["Carat band"] = pd.cut(
        predictions["carat"], CARAT_BANDS, right=False,
        labels=["Under 1", "1 to under 1.5", "1.5 to under 2", "2 to under 2.5", "2.5 and above"],
    )
    for name, column, edges in (
        ("Carat quintile", "carat", "carat_quintile_edges"),
        ("Price decile", "actual", "price_decile_edges"),
    ):
        cuts = [-inf, *constants[edges], inf]
        groups[name] = pd.cut(predictions[column], cuts, labels=range(1, len(cuts)))
    groups["Audit flag"] = np.where(details[FLAGS].any(axis=1), "Flagged", "Unflagged")
    groups["Extreme flag"] = np.where(aligned["extreme_any"], "Flagged", "Unflagged")
    return groups.rename(columns=str.capitalize)


def _subgroup_metrics(predictions: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    residual = predictions["actual"] - predictions["predicted"]
    errors = predictions[["row_id"]].assign(
        residual=residual, absolute=residual.abs(), squared=residual**2,
        under=residual > 0, over=residual < 0,
    )
    results = []
    for name in groups:
        result = errors.groupby(groups[name].rename("level"), observed=True).agg(
            listings=("row_id", "nunique"), predictions=("row_id", "size"),
            rmse=("squared", "mean"), mae=("absolute", "mean"), mean_residual=("residual", "mean"),
            residual_p5=("residual", lambda values: values.quantile(0.05)),
            residual_median=("residual", "median"),
            residual_p95=("residual", lambda values: values.quantile(0.95)),
            underprediction_rate=("under", "mean"), overprediction_rate=("over", "mean"),
        ).reset_index()
        result["rmse"] = np.sqrt(result["rmse"])
        results.append(result.assign(subgroup=name))
    return pd.concat(results, ignore_index=True)


def benchmark_estimators():
    """Yield the fixed model name, ordered predictor names, and fresh estimator."""
    for name, terms, log_price in MODELS:
        if missing_parents(list(terms)):
            raise ValueError(f"{name} has terms with missing parents")
        estimator = (
            price_pipeline(LinearRegression(), columns=terms, log_price=log_price)
            if terms else DummyRegressor(strategy=CONSTANTS[name])
        )
        yield name, terms, estimator


def evaluate_benchmarks() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every rung on identical rows and return fold and subgroup scores."""
    cv = ModelChoiceCV()
    score_tables, subgroup_tables = [], []
    validation_rows, groups = None, None
    keys = ["repeat", "fold", "row_id", "group_id", "carat", "actual"]

    for name, terms, estimator in benchmark_estimators():
        predictions, scores = cv.evaluate(estimator, fold_diagnostics=_fold_diagnostics)
        if len(scores) != N_FOLDS * N_REPEATS or not np.isfinite(predictions["predicted"]).all():
            raise ValueError(f"{name} lacks a finite prediction or a fold score")
        if validation_rows is None:
            validation_rows = predictions[keys]
            groups = _validation_groups(predictions)
        elif not predictions[keys].equals(validation_rows):
            raise ValueError(f"{name} scores different validation listings")
        score_tables.append(scores.drop(columns="params").assign(model=name, predictors=len(terms)))
        subgroup_tables.append(_subgroup_metrics(predictions, groups).assign(model=name))
    return pd.concat(score_tables, ignore_index=True), pd.concat(subgroup_tables, ignore_index=True)


def _table(headers, rows) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


def _distribution(scores: pd.Series, decimals: int = 2) -> str:
    valid = scores.dropna()
    if valid.empty:
        return "—"
    mean, sd = valid.mean(), valid.std()
    p5, p95 = valid.quantile([0.05, 0.95])
    return f"{mean:,.{decimals}f} ± {sd:,.{decimals}f} [{p5:,.{decimals}f}, {p95:,.{decimals}f}]"


def benchmark_report(scores: pd.DataFrame, subgroups: pd.DataFrame) -> str:
    models = {name: part.set_index(["repeat", "fold"]) for name, part in scores.groupby("model", sort=False)}
    carat_bands = subgroups[subgroups["subgroup"] == "Carat band"]
    listings = carat_bands.loc[carat_bands["model"] == MODELS[0][0], "listings"].sum()
    lines = [
        "# Section 8 · OLS benchmarks",
        "",
        f"Eight fixed benchmarks score the same {listings:,} model-choice listings, once per repeat, "
        "on the 50 committed folds. Every OLS model has an intercept. Log-price predictions use a "
        "Duan smearing factor estimated in each training fold. All price errors are in USD.",
        "",
        "Run `venv/bin/python -m src.benchmarks` to reproduce this report and the fold-level and "
        "subgroup tables in `outputs/benchmarks/`.",
        "",
        "## Validation performance",
        "",
        "Cells show mean ± sample SD [5th, 95th percentile] over the folds. The spread is descriptive.",
        "",
    ]
    lines += _table(["Model", "Predictors", "RMSE", "MAE", "R²"], [
        [name, len(terms), _distribution(models[name]["rmse"]), _distribution(models[name]["mae"]),
         _distribution(models[name]["r2"], 4)]
        for name, terms, _ in MODELS
    ])
    lines += [
        "## Error distribution and generalisation gaps",
        "",
        "Gaps are validation error minus training error in the same fold. Adjusted R² describes "
        "the training fit on its original target scale. Log RMSE compares log actual price and log "
        "dollar prediction and is undefined for folds containing non-positive predictions.",
        "",
    ]
    lines += _table(["Model", "Median absolute error", "Log RMSE", "Folds with log RMSE", "RMSE gap", "MAE gap",
                     "Training adjusted R²"], [
        [name, _distribution(part["median_ae"]), _distribution(part["log_rmse"], 4),
         int(part["log_rmse"].count()), _distribution(part["rmse_gap"]), _distribution(part["mae_gap"]),
         _distribution(part["train_adjusted_r2"], 4)]
        for name, part in models.items()
    ])
    lines += [
        "## Paired feature gains",
        "",
        "A positive gain means the larger model lowered the error on the same validation rows.",
        "",
    ]
    paired = []
    for label, before, after in PAIRED_STEPS:
        reduced, expanded = models[MODELS[before][0]], models[MODELS[after][0]]
        rmse_gain = reduced["rmse"] - expanded["rmse"]
        mae_gain = reduced["mae"] - expanded["mae"]
        paired.append([
            label, f"{rmse_gain.mean():+.2f}", f"{rmse_gain.std():.2f}", int((rmse_gain > 0).sum()),
            f"{mae_gain.mean():+.2f}", f"{mae_gain.std():.2f}", int((mae_gain > 0).sum()),
        ])
    lines += _table(["Added predictors", "Mean RMSE gain", "RMSE gain SD", "RMSE folds improved",
                     "Mean MAE gain", "MAE gain SD", "MAE folds improved"], paired)
    lines += [
        "## Error by carat band",
        "",
        "Errors pool validation predictions across repeats. Counts are unique listings within each "
        "band. A negative mean residual (actual minus prediction) indicates overprediction.",
        "",
    ]
    lines += _table(["Model", "Carat band", "Listings", "RMSE", "MAE", "Mean residual"], [
        [row.model, row.level, f"{row.listings:,}", f"{row.rmse:,.2f}", f"{row.mae:,.2f}",
         f"{row.mean_residual:+,.2f}"]
        for row in carat_bands.itertuples(index=False)
    ])
    largest = carat_bands[carat_bands["level"] == "2.5 and above"].set_index("model")
    carat, full = largest.loc[MODELS[3][0]], largest.loc[MODELS[-1][0]]
    lines += [
        f"For the {full['listings']} listings at 2.5 carats and above, pooled RMSE was "
        f"USD {carat['rmse']:,.2f} for log-price carat-only OLS and USD {full['rmse']:,.2f} "
        "for the full candidate.",
        "",
        "The subgroup table also covers carat quintiles, actual-price deciles, cut, color, clarity, "
        "audit flags, and extreme flags fitted inside each training fold. It gives counts, residual "
        "percentiles and signed error rates, including for the most expensive decile. Extreme flag membership can vary "
        "across repeats.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    scores, subgroups = evaluate_benchmarks()
    report = benchmark_report(scores, subgroups)
    BENCHMARK_OUTPUTS.mkdir(parents=True, exist_ok=True)
    scores.to_csv(BENCHMARK_OUTPUTS / "fold_scores.csv", index=False)
    subgroups.to_csv(BENCHMARK_OUTPUTS / "subgroup_scores.csv", index=False)
    BENCHMARK_REPORT.write_text(report, encoding="utf-8", newline="\n")
    print(f"Wrote {BENCHMARK_REPORT.relative_to(PROJECT_ROOT)} and {BENCHMARK_OUTPUTS.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
