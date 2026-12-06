"""Compare dollar and log-price carat-only OLS on the same folds (guide section 7)."""

from math import isinf

import pandas as pd
from sklearn.linear_model import LinearRegression

from src.config import CARAT_BASELINE_REPORT, PROJECT_ROOT
from src.split import N_FOLDS, N_REPEATS
from src.validation import ModelChoiceCV, carat_band_metrics, price_pipeline


def compare_carat_baselines() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return paired listing predictions and fold scores, in dollars."""
    cv = ModelChoiceCV()
    dollar, dollar_scores = cv.evaluate(
        price_pipeline(LinearRegression(), columns=("log_carat_c",), log_price=False)
    )
    log, log_scores = cv.evaluate(
        price_pipeline(LinearRegression(), columns=("log_carat_c",), log_price=True)
    )

    keys = ["repeat", "fold", "row_id", "group_id", "carat", "actual"]
    if not dollar[keys].equals(log[keys]):
        raise ValueError("the two models must score the same listings in every fold")

    fold_keys = ["repeat", "fold", "listings"]
    folds = dollar_scores[fold_keys + ["mae", "rmse"]].merge(
        log_scores[fold_keys + ["mae", "rmse"]],
        on=fold_keys, suffixes=("_dollar", "_log"), validate="one_to_one",
    )
    if len(folds) != N_REPEATS * N_FOLDS:
        raise ValueError("the two models must score all committed folds")
    for metric in ("mae", "rmse"):
        folds[f"{metric}_difference"] = folds[f"{metric}_log"] - folds[f"{metric}_dollar"]
    return dollar.rename(columns={"predicted": "dollar"}).assign(log=log["predicted"]), folds


def _table(headers, rows) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


def _money(value: float, signed: bool = False) -> str:
    if pd.isna(value):
        return "—"
    return format(value, "+,.2f" if signed else ",.2f")


def _band_label(interval: pd.Interval) -> str:
    if interval.left == 0:
        return f"Under {interval.right:g}"
    if isinf(interval.right):
        return f"{interval.left:g} and above"
    return f"{interval.left:g} to under {interval.right:g}"


def baseline_report(predictions: pd.DataFrame, folds: pd.DataFrame) -> str:
    listings = predictions["row_id"].nunique()
    lines = [
        "# Section 7 · Carat-only regression baseline",
        "",
        f"Both OLS models use an intercept and log(carat), centred on the training rows. The comparison "
        f"covers {listings:,} model-choice listings under the main cleaning policy, with five grouped folds "
        f"in each of ten repeats. The log-price model uses Duan's smearing factor from each fold's training "
        f"residuals. All errors below are in dollars.",
        "",
        "Reproduce from the project root with `venv/bin/python -m src.baseline`.",
        "",
        "## Across folds",
        "",
        "Each row summarises the 50 fold scores. SD is the sample standard deviation across folds. "
        "Paired differences are log-price fit minus dollar-price fit on the same fold.",
        "",
    ]
    summary = []
    for label in ("MAE", "RMSE"):
        metric = label.lower()
        dollar, log, difference = (folds[f"{metric}_{suffix}"] for suffix in ("dollar", "log", "difference"))
        summary.append([
            label, _money(dollar.mean()), _money(dollar.std()), _money(log.mean()), _money(log.std()),
            _money(difference.mean(), signed=True), _money(difference.std()), int((difference < 0).sum()),
        ])
    lines += _table([
        "Metric", "Dollar mean", "Dollar SD", "Log mean", "Log SD",
        "Mean difference", "Difference SD", "Folds with lower log error",
    ], summary)
    wins = ((folds["mae_difference"] < 0) & (folds["rmse_difference"] < 0)).sum()
    lines += [f"The log-price fit had lower MAE and RMSE in {wins} of {len(folds)} folds.", ""]

    lines += [
        "## By carat band",
        "",
        "Errors pool the out-of-fold predictions across repeats. Each listing is counted once. "
        "A negative mean residual (actual minus predicted) indicates overprediction.",
        "",
    ]
    dollar_bands = carat_band_metrics(predictions.rename(columns={"dollar": "predicted"}))
    log_bands = carat_band_metrics(predictions.rename(columns={"log": "predicted"}))
    band_rows = []
    for interval, dollar in dollar_bands.iterrows():
        log = log_bands.loc[interval]
        band_rows.append([
            _band_label(interval), f"{dollar['listings']:,.0f}",
            _money(dollar["mae"]), _money(log["mae"]), _money(log["mae"] - dollar["mae"], signed=True),
            _money(dollar["rmse"]), _money(log["rmse"]), _money(log["rmse"] - dollar["rmse"], signed=True),
            _money(dollar["mean_residual"], signed=True), _money(log["mean_residual"], signed=True),
        ])
    lines += _table([
        "Carats", "Listings", "Dollar MAE", "Log MAE", "MAE difference",
        "Dollar RMSE", "Log RMSE", "RMSE difference", "Dollar mean residual", "Log mean residual",
    ], band_rows)
    largest = log_bands.iloc[-1]
    lines += [
        f"The largest band has {largest['listings']:,.0f} unique listings. Its log-price RMSE was "
        f"${_money(largest['rmse'])} versus ${_money(dollar_bands['rmse'].iloc[-1])} for the dollar-price fit.",
        "",
    ]

    lines += ["## Fold scores", ""]
    lines += _table([
        "Repeat", "Fold", "Listings", "Dollar MAE", "Log MAE", "MAE difference",
        "Dollar RMSE", "Log RMSE", "RMSE difference",
    ], [
        [
            row.repeat, row.fold, f"{row.listings:,}",
            _money(row.mae_dollar), _money(row.mae_log), _money(row.mae_difference, signed=True),
            _money(row.rmse_dollar), _money(row.rmse_log), _money(row.rmse_difference, signed=True),
        ]
        for row in folds.itertuples(index=False)
    ])
    return "\n".join(lines)


def main() -> None:
    predictions, folds = compare_carat_baselines()
    CARAT_BASELINE_REPORT.write_text(baseline_report(predictions, folds), encoding="utf-8", newline="\n")
    print(f"Wrote {CARAT_BASELINE_REPORT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
