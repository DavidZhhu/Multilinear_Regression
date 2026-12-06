"""OLS specification, residual, collinearity and influence checks (guide section 10)."""

import json
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.stattools import jarque_bera

from src.clean import FLAGS, extreme_inputs, fit_extreme_cutoffs, flag_extremes
from src.config import (
    CARAT_BANDS, DIAGNOSTICS_FIGURES, DIAGNOSTICS_OUTPUTS, DIAGNOSTICS_REPORT, PROJECT_ROOT, SELECTION_SPECS,
)
from src.data import load_model_choice
from src.validation import DiamondFeatures, ModelChoiceCV, dollar_metrics

LARGE_CARAT = CARAT_BANDS[-2]


def _design(features: DiamondFeatures, rows: pd.DataFrame) -> pd.DataFrame:
    return sm.add_constant(features.transform(rows), has_constant="add")


def _fit(matrix: pd.DataFrame, target: pd.Series):
    fit = sm.OLS(target, matrix).fit()
    if fit.model.rank != matrix.shape[1]:
        raise ValueError("rank-deficient OLS diagnostic design")
    return fit


def _dollar_prediction(fit, validation, *, log_price=True):
    values = fit.predict(validation).to_numpy()
    return np.exp(values) * np.exp(fit.resid).mean() if log_price else values


def _leverage_and_cook(fit):
    x = fit.model.exog
    inverse = fit.model.pinv_wexog.T
    leverage = np.einsum("ij,ij->i", x, inverse)
    residuals = np.asarray(fit.resid)
    cooks = residuals**2 * leverage / (fit.mse_resid * x.shape[1] * (1 - leverage)**2)
    return leverage, cooks


def influence_measures(fit) -> pd.DataFrame:
    """Calculate exact case-deletion diagnostics without refitting OLS for each listing."""
    leverage, cooks = _leverage_and_cook(fit)
    x = fit.model.exog
    n, p = x.shape
    resid = np.asarray(fit.resid)
    remaining = 1 - leverage
    deleted_mse = (fit.ssr - resid**2 / remaining) / (fit.df_resid - 1)
    studentized = resid / np.sqrt(deleted_mse * remaining)
    dffits = studentized * np.sqrt(leverage / remaining)
    inverse = fit.model.pinv_wexog.T
    beta_scale = np.sqrt(np.diag(fit.normalized_cov_params))
    dfbetas = (inverse / beta_scale) * (resid / (remaining * np.sqrt(deleted_mse)))[:, None]
    peak = np.argmax(np.abs(dfbetas), axis=1)
    peak_values = dfbetas[np.arange(n), peak]
    return pd.DataFrame({
        "fitted_log_price": np.asarray(fit.fittedvalues), "log_residual": resid,
        "leverage": leverage, "studentized_external": studentized, "cooks_d": cooks, "dffits": dffits,
        "largest_dfbeta_term": np.asarray(fit.model.exog_names)[peak], "largest_dfbeta": peak_values,
        "flag_studentized": np.abs(studentized) > 3, "flag_leverage": leverage > 2 * p / n,
        "flag_cook": cooks > 4 / n, "flag_dffits": np.abs(dffits) > 2 * np.sqrt(p / n),
        "flag_dfbeta": np.abs(peak_values) > 2 / np.sqrt(n),
    }, index=fit.resid.index)


@dataclass
class DiagnosticFit:
    name: str
    result: object
    rows: pd.DataFrame
    influence: pd.DataFrame
    vif: pd.Series
    statistics: dict


def diagnose_fit(name, matrix, rows, flags) -> DiagnosticFit:
    fit = _fit(matrix, np.log(rows["price"]))
    reset = linear_reset(fit, power=3, use_f=True, cov_type="cluster", cov_kwds={"groups": rows["group_id"]})
    bp_lm, bp_p, _, _ = het_breuschpagan(fit.resid, matrix)
    jb, jb_p, skew, kurtosis = jarque_bera(fit.resid)
    standardized = matrix.iloc[:, 1:].apply(lambda x: (x - x.mean()) / x.std(ddof=0))
    correlation = standardized.T @ standardized / len(matrix)
    vif = pd.Series(np.diag(np.linalg.inv(correlation)), index=standardized.columns, name="vif")
    influence = flags.join(influence_measures(fit))
    statistics = {
        "model": name, "listings": len(rows), "coefficients": matrix.shape[1],
        "reset_f": float(reset.statistic), "reset_p": float(reset.pvalue),
        "bp_lm": bp_lm, "bp_p": bp_p, "jb": jb, "jb_p": jb_p, "skew": skew, "kurtosis": kurtosis,
        "condition_raw": fit.condition_number,
        "condition_standardized": np.linalg.cond(sm.add_constant(standardized, has_constant="add")),
        "carat_volume_corr": np.log(rows["carat"]).corr(np.log(rows["x"] * rows["y"] * rows["z"])),
        "residual_sd": np.sqrt(fit.mse_resid), "max_vif": float(vif.max()),
        "max_vif_term": vif.idxmax(), "large_carat_mean_residual": influence.loc[
            influence["large_carat"], "log_residual",
        ].mean(),
        **{column: int(influence[column].sum()) for column in influence if column.startswith("flag_")},
    }
    return DiagnosticFit(name, fit, rows, influence, vif, statistics)


def _flagged_rows(rows):
    extremes = flag_extremes(rows, fit_extreme_cutoffs(rows))
    return rows[["group_id", "price", "carat", "cut", "color", "clarity", "x", "y", "z", "depth", "table", *FLAGS]].assign(
        extreme_any=extremes["extreme_any"],
        carat_to_estimate=extreme_inputs(rows)["carat_to_estimate"],
        carat_weight_flag=extremes["carat_to_estimate_robust_z"] | extremes["carat_to_estimate_iqr"],
        large_carat=rows["carat"] >= LARGE_CARAT,
    )


def _features(spec):
    return DiamondFeatures(design=spec["design"], columns=tuple(spec["columns"]))


def _training_influence_refit(fit, train, spec, validation):
    """Apply a training-only Cook screen and recalculate fold preprocessing for the refit."""
    _, cooks = _leverage_and_cook(fit)
    keep = cooks <= 4 / len(train)
    retained = train.loc[keep]
    transformer = _features(spec).fit(retained)
    trimmed = _fit(_design(transformer, retained), np.log(retained["price"]))
    return _dollar_prediction(trimmed, _design(transformer, validation)), len(train) - len(retained)


def _sensitivity_scores(models):
    records = []
    for repeat, fold, train, validation in ModelChoiceCV().partitions():
        large = validation["carat"] >= LARGE_CARAT
        actual = validation["price"]
        for name, spec in models.items():
            transformer = _features(spec).fit(train)
            train_x, val_x = _design(transformer, train), _design(transformer, validation)
            primary = _fit(train_x, np.log(train["price"]))
            trimmed, removed = _training_influence_refit(primary, train, spec, validation)
            comparisons = [
                ("Primary log-price OLS", _dollar_prediction(primary, val_x), 0),
                ("Cook sensitivity", trimmed, removed),
            ]
            if name == "BIC score OLS":
                comparison = _fit(train_x, train["price"])
                comparisons.append(("Dollar-price sensitivity", _dollar_prediction(comparison, val_x, log_price=False), 0))
            for scenario, predicted, dropped in comparisons:
                if not np.isfinite(predicted).all():
                    raise ValueError(f"nonfinite sensitivity prediction for {name}, fold {repeat}/{fold}")
                records.append({
                    "model": name, "scenario": scenario, "repeat": repeat, "fold": fold,
                    "validation_listings": len(validation), "removed_training_listings": dropped,
                    **dollar_metrics(actual, predicted),
                    "large_listings": int(large.sum()),
                    "large_sse": float(np.sum((actual[large] - predicted[large]) ** 2)),
                    "nonpositive_predictions": int((predicted <= 0).sum()),
                })
    return pd.DataFrame(records)


def _coefficient_sensitivity(result: DiagnosticFit):
    """Compare coefficients in the same coordinate system to isolate training-row removal."""
    fit, influence = result.result, result.influence
    keep = ~influence["flag_cook"]
    x = pd.DataFrame(fit.model.exog, columns=fit.model.exog_names, index=influence.index)
    y = np.log(result.rows["price"])
    smaller = _fit(x.loc[keep], y.loc[keep])
    changes = smaller.params - fit.params
    return pd.DataFrame({
        "model": result.name, "term": fit.params.index, "main": fit.params.to_numpy(),
        "cook_sensitivity": smaller.params.to_numpy(), "change": changes.to_numpy(),
        "standardized_change": (changes * x.std(ddof=0)).to_numpy(),
    })


def _points(axis, x, y, *, smooth=True):
    axis.scatter(x, y, s=4, alpha=0.13, color="#2258a0", edgecolors="none")
    if smooth:
        pairs = pd.DataFrame({"x": np.asarray(x), "y": np.asarray(y)})
        bins = pd.qcut(pairs["x"], 30, duplicates="drop")
        trend = pairs.groupby(bins, observed=True).mean()
        axis.plot(trend["x"], trend["y"], color="#ad5916", lw=1.7)


def _figure_name(name):
    return name.lower().replace(" ", "_") + ".png"


def diagnostic_figure(diagnostic: DiagnosticFit) -> None:
    fit, influence, rows = diagnostic.result, diagnostic.influence, diagnostic.rows
    fig, axes = plt.subplots(3, 3, figsize=(13.6, 10.2), layout="constrained")
    fig.suptitle(diagnostic.name + " · Model-choice diagnostics", fontweight="bold")
    a = axes.flat
    resid, fitted = influence["log_residual"], influence["fitted_log_price"]
    _points(a[0], fitted, resid)
    a[0].axhline(0, color="#45566d", linewidth=0.7)
    a[0].set(title="Residual versus fitted", xlabel="Fitted log price", ylabel="Log residual")
    _points(a[1], fitted, np.sqrt(np.abs(influence["studentized_external"])))
    a[1].set(title="Residual spread", xlabel="Fitted log price", ylabel="√|Studentised residual|")
    (normal, ordered), (slope, intercept, _) = stats.probplot(resid)
    _points(a[2], normal, ordered, smooth=False)
    a[2].plot(normal, intercept + slope * normal, color="#ad5916", lw=1.3)
    a[2].set(title="Normal Q–Q", xlabel="Normal quantile", ylabel="Log residual quantile")
    a[3].hist(resid, bins=55, color="#2258a0", alpha=.85)
    a[3].set(title="Residual histogram", xlabel="Log residual", ylabel="Listings")
    _points(a[4], influence["leverage"], influence["studentized_external"], smooth=False)
    top = influence.sort_values("cooks_d", ascending=False, kind="stable").drop_duplicates("group_id").head(3)
    a[4].scatter(top["leverage"], top["studentized_external"], s=26, color="#ad5916")
    for row in top.itertuples():
        a[4].annotate(str(row.group_id), (row.leverage, row.studentized_external), xytext=(4, 4),
                      textcoords="offset points", fontsize=8)
    a[4].set(title="Leverage and influence", xlabel="Leverage", ylabel="Studentised residual")

    partials = [
        ("Log carat", np.log(rows["carat"]), ("log_carat", "carat_ge_", "carat_x_")),
        ("Log volume", np.log(rows["x"] * rows["y"] * rows["z"]), ("log_volume",)),
        ("Depth", rows["depth"], ("depth_c",)),
        ("Table", rows["table"], ("table_c", "table_x_cut")),
    ]
    design = pd.DataFrame(fit.model.exog, index=rows.index, columns=fit.model.exog_names)
    for axis, (label, values, prefixes) in zip(a[5:], partials, strict=True):
        columns = [column for column in fit.model.exog_names if column.startswith(prefixes)]
        if columns:
            component = design[columns] @ fit.params[columns]
            _points(axis, values, resid + component)
            axis.set(xlabel=label, ylabel="Combined component + residual")
        else:
            axis.text(.5, .5, "Term excluded", ha="center", va="center", transform=axis.transAxes)
            axis.set(xticks=[], yticks=[])
        axis.set_title(f"Partial residual · {label}")
    for axis in a:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=.16)
        axis.set_axisbelow(True)
    fig.savefig(DIAGNOSTICS_FIGURES / _figure_name(diagnostic.name), dpi=135)
    plt.close(fig)


def _table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


def _pvalue(value):
    return f"{value:.2g}" if value >= 1e-300 else "<1e-300"


def _paired_sensitivity(scores):
    keys = ["model", "repeat", "fold"]
    main = scores[scores["scenario"] == "Primary log-price OLS"].set_index(keys)
    for (model, scenario), scored in scores.groupby(["model", "scenario"], sort=False):
        if scenario == "Primary log-price OLS":
            continue
        comparison = scored.set_index(keys)
        baseline = main.loc[comparison.index]
        if not comparison["validation_listings"].equals(baseline["validation_listings"]):
            raise ValueError("sensitivity fits use different validation rows")
        yield {
            "model": model, "scenario": scenario, "folds": len(comparison),
            "main_rmse": baseline["rmse"].mean(), "sensitivity_rmse": comparison["rmse"].mean(),
            "rmse_change": (comparison["rmse"] - baseline["rmse"]).mean(),
            "mae_change": (comparison["mae"] - baseline["mae"]).mean(),
            "folds_rmse_improved": int((comparison["rmse"] < baseline["rmse"]).sum()),
            "mean_training_exclusions": comparison["removed_training_listings"].mean(),
            "main_large_rmse": np.sqrt(baseline["large_sse"].sum() / baseline["large_listings"].sum()),
            "sensitivity_large_rmse": np.sqrt(comparison["large_sse"].sum() / comparison["large_listings"].sum()),
            "nonpositive_predictions": comparison["nonpositive_predictions"].sum(),
        }


def diagnostic_report(models, sensitivity, coefficient_changes) -> str:
    stats_rows = [model.statistics for model in models]
    bic = next(model for model in models if model.name == "BIC score OLS")
    large_count = int(bic.influence["large_carat"].sum())
    lines = [
        "# Section 10 · OLS assumptions and regression diagnostics",
        "",
        f"The seven Section 9 specifications use {len(bic.rows):,} main-policy model-choice listings. "
        "Diagnostic tests and influence flags are exploratory. The paired validation checks hold "
        "the formula and validation listings fixed and refit within the 50 committed training folds.",
        "",
        "Run `venv/bin/python -m src.diagnostics` to reproduce this report, figures and the CSV tables "
        "in `outputs/diagnostics/`.",
        "",
        "## Specification, variance and residual tails",
        "",
        "RESET uses squared and cubed fitted values and stone-clustered covariance. The Koenker "
        "Breusch–Pagan and Jarque–Bera statistics use their usual reference distributions. Treat "
        "their p-values as diagnostic given the repeated listings. See the residual shapes and "
        "validation errors alongside the tests.",
        "",
    ]
    lines += _table(["Model", "RESET F", "p", "BP LM", "p", "JB", "p", "Skew", "Kurtosis"], [
        [r["model"], f"{r['reset_f']:.2f}", _pvalue(r["reset_p"]), f"{r['bp_lm']:.2f}",
         _pvalue(r["bp_p"]), f"{r['jb']:,.1f}", _pvalue(r["jb_p"]), f"{r['skew']:.2f}", f"{r['kurtosis']:.2f}"]
        for r in stats_rows
    ])
    lines += [
        "![Residual, spread, Q–Q, influence and partial-residual plots for BIC score OLS.]"
        "(figures/diagnostics/bic_score_ols.png)",
        "",
        "Orange curves show means over fitted-value or predictor bins. In the leverage plot, "
        "labels identify the three stones with the largest listing-level Cook distances. Partial "
        "residuals include all retained terms that directly use the displayed predictor.",
        "",
        "The residual plots show changes in spread and heavy tails. The RESET statistic is much "
        "smaller for the variant-augmented score model than for the original score model, and "
        "the augmented model still shows evidence of remaining specification error.",
        "",
    ]
    lines += [f"- [{m.name}](figures/diagnostics/{_figure_name(m.name)})" for m in models if m is not bic]
    lines += [
        "", "## Multicollinearity", "",
        f"Log carat and log volume have correlation **{bic.statistics['carat_volume_corr']:.5f}**. "
        "The raw condition number includes the intercept. The scaled condition number centres "
        "and standardises each predictor to unit population standard deviation and retains the intercept. "
        "The working table lists the VIF of every predictor.",
        "",
    ]
    lines += _table(["Model", "Log carat VIF", "Log volume VIF", "Largest VIF", "Term",
                     "Raw condition number", "Scaled condition number"], [
        [m.name, f"{m.vif.get('log_carat_c', np.nan):,.1f}", f"{m.vif.get('log_volume', np.nan):,.1f}",
         f"{m.statistics['max_vif']:,.1f}", m.statistics["max_vif_term"],
         f"{m.statistics['condition_raw']:,.1f}", f"{m.statistics['condition_standardized']:,.1f}"]
        for m in models
    ])
    lines += [
        "## Influential listings",
        "",
        "Flag thresholds are |externally studentised residual| > 3, leverage > 2p/n, Cook’s D > 4/n, "
        "|DFFITS| > 2√(p/n), and maximum |DFBETAS| > 2/√n, with p including the intercept. "
        "The thresholds mark listings for review. The primary fits retain the main-policy sample.",
        "",
    ]
    lines += _table(["Model", "Studentised", "Leverage", "Cook", "DFFITS", "DFBETAS", "Mean log residual at ≥2.5 ct"], [
        [r["model"], *(f"{r[f'flag_{k}']:,}" for k in ("studentized", "leverage", "cook", "dffits", "dfbeta")),
         f"{r['large_carat_mean_residual']:+.3f}"]
        for r in stats_rows
    ])
    notable = bic.influence.nlargest(5, "cooks_d")
    if 41021 in bic.influence.index and 41021 not in notable.index:
        notable = pd.concat([notable, bic.influence.loc[[41021]]])
    lines += [
        f"The model-choice sample contains {large_count} listings at 2.5 carats and above. Below are "
        "the largest Cook distances for BIC score OLS and the known carat-to-volume mismatch at "
        "row 41021. The full flagged table carries the stone ID, measurements, audit flags, and "
        "influence statistics for every flagged entry.",
        "",
    ]
    lines += _table(["Row ID", "Stone ID", "Carat", "USD", "Carat ÷ estimated carat", "Cook’s D", "Log residual"], [
        [row_id, r.group_id, f"{r.carat:g}", f"{r.price:,}", f"{r.carat_to_estimate:.3f}",
         f"{r.cooks_d:.5f}", f"{r.log_residual:+.3f}"]
        for row_id, r in notable.iterrows()
    ])
    lines += [
        "## Matched validation sensitivity",
        "",
        "The Cook screen uses each training fit’s Cook distance. The refit re-estimates feature "
        "centring and smearing on the retained training rows and predicts the same validation rows. "
        "The dollar-price sensitivity uses the BIC score formula directly in dollars. The large-diamond "
        "RMSE pools validation predictions, while overall RMSE averages fold scores.",
        "",
    ]
    lines += _table(["Model", "Sensitivity", "Mean train exclusions", "Primary RMSE", "Sensitivity RMSE",
                     "RMSE change", "MAE change", "RMSE folds improved", "Primary large RMSE",
                     "Sensitivity large RMSE", "Nonpositive predictions"], [
        [r.model, r.scenario, f"{r.mean_training_exclusions:.1f}", f"{r.main_rmse:,.2f}",
         f"{r.sensitivity_rmse:,.2f}", f"{r.rmse_change:+.2f}", f"{r.mae_change:+.2f}", r.folds_rmse_improved,
         f"{r.main_large_rmse:,.2f}", f"{r.sensitivity_large_rmse:,.2f}", f"{r.nonpositive_predictions:,}"]
        for r in sensitivity.itertuples(index=False)
    ])
    shifts = coefficient_changes.loc[coefficient_changes.groupby("model", sort=False)["standardized_change"]
                                     .apply(lambda values: values.abs().idxmax())]
    lines += [
        "Coefficient changes below use a common basis from the full model-choice fit to make "
        "coefficients comparable. Changes are reported per original predictor standard deviation.",
        "",
    ]
    lines += _table(["Model", "Largest shift", "Change in log-price coefficient (standardised)"], [
        [r.model, r.term, f"{r.standardized_change:+.4f}"] for r in shifts.itertuples(index=False)
    ])
    lines += [
        "## Specification decision",
        "",
        "Carry the Section 9 candidates into regularisation and stability analysis. Retain the main "
        "cleaning policy and reserve the Cook screen for sensitivity. Review log carat and log volume "
        "jointly when interpreting coefficients. The original dollar-versus-log benchmark and cubic "
        "checks are reported in [Section 7](carat_baseline.md) and [Section 9](ols_selection.md).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    specs = json.loads(SELECTION_SPECS.read_text(encoding="utf-8"))
    if (specs["target"], specs["cleaning_version"], specs["source_sample"]) != ("log_price", "main", "model_choice"):
        raise ValueError("Section 10 requires the main model-choice log-price specifications")
    models = specs["models"]
    rows = load_model_choice()
    flags = _flagged_rows(rows)
    fitted = []
    for name, spec in models.items():
        features = _features(spec).fit(rows)
        fitted.append(diagnose_fit(name, _design(features, rows), rows, flags))
    sensitivity_scores = _sensitivity_scores(models)
    sensitivity = pd.DataFrame(_paired_sensitivity(sensitivity_scores))
    coefficient_changes = pd.concat([_coefficient_sensitivity(fit) for fit in fitted], ignore_index=True)
    report = diagnostic_report(fitted, sensitivity, coefficient_changes)

    flagged = []
    for fit in fitted:
        cases = fit.influence
        reasons = [column for column in cases if column.startswith("flag_")]
        flags = cases[reasons + [*FLAGS, "extreme_any", "large_carat"]].any(axis=1)
        flagged.append(cases.loc[flags].assign(model=fit.name).reset_index())
    tables = {
        "diagnostic_tests": pd.DataFrame([fit.statistics for fit in fitted]),
        "vif": pd.concat([fit.vif.rename_axis("term").reset_index().assign(model=fit.name) for fit in fitted]),
        "flagged_listings": pd.concat(flagged, ignore_index=True),
        "sensitivity_folds": sensitivity_scores,
        "sensitivity_summary": sensitivity,
        "coefficient_sensitivity": coefficient_changes,
    }
    DIAGNOSTICS_OUTPUTS.mkdir(parents=True, exist_ok=True)
    DIAGNOSTICS_FIGURES.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(DIAGNOSTICS_OUTPUTS / f"{name}.csv", index=False)
    for fit in fitted:
        diagnostic_figure(fit)
    DIAGNOSTICS_REPORT.write_text(report, encoding="utf-8", newline="\n")
    print(f"Wrote {DIAGNOSTICS_REPORT.relative_to(PROJECT_ROOT)} and {DIAGNOSTICS_OUTPUTS.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
