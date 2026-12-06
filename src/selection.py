"""Grouped variant validation and hierarchical AIC/BIC selection (guide section 9)."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import (
    EDA_HYPOTHESES, EDA_HYPOTHESES_SHA256, PROJECT_ROOT, SELECTION_OUTPUTS,
    SELECTION_REPORT, SELECTION_SPECS,
)
from src.data import load_model_choice
from src.features import Centring, build_benchmark, build_terms, build_variants
from src.split import N_FOLDS, N_REPEATS
from src.terms import CANDIDATE_TERMS, VARIANT_COLUMNS, VARIANT_TERMS, benchmark_parents, benchmark_terms
from src.validation import ModelChoiceCV, dollar_metrics

SCORE_TERMS = tuple(t.name for t in CANDIDATE_TERMS)
SCORE_COLUMNS = {**{name: [name] for name in SCORE_TERMS}, **VARIANT_COLUMNS}
SCORE_PARENTS = {t.name: t.parents for t in (*CANDIDATE_TERMS, *VARIANT_TERMS)}
ONE_HOT_COLUMNS = benchmark_terms()
ONE_HOT_PARENTS = benchmark_parents()
VARIANTS = tuple(t.name for t in VARIANT_TERMS)
METRICS = ("log_rmse", "rmse", "mae")


@dataclass(frozen=True)
class Fit:
    terms: tuple[str, ...]
    columns: tuple[str, ...]
    beta: np.ndarray
    aic: float
    bic: float
    adjusted_r2: float
    residual_sd: float
    condition_number: float


class LogPriceDesign:
    """Fit many column subsets on exactly the same rows and log target."""

    def __init__(self, train: pd.DataFrame, validation: pd.DataFrame | None = None, *, one_hot=False):
        self.centring = Centring.fit(train)
        self.groups = ONE_HOT_COLUMNS if one_hot else SCORE_COLUMNS
        self.parents = ONE_HOT_PARENTS if one_hot else SCORE_PARENTS
        self.train_x = self._matrix(train, one_hot)
        self.train_y = np.log(train["price"].to_numpy(dtype=float))
        self.validation_x = self._matrix(validation, one_hot) if validation is not None else None
        self.validation_price = validation["price"].to_numpy(dtype=float) if validation is not None else None
        self.columns = ("intercept", *(column for group in self.groups.values() for column in group))
        self.positions = {name: i for i, name in enumerate(self.columns)}
        self.n = len(train)
        self.tss = np.sum((self.train_y - self.train_y.mean()) ** 2)

        # An orthogonal projection preserves each subset's least-squares objective.
        # Compress the common design once so candidate fits only solve small systems.
        qr = np.linalg.qr(np.column_stack((self.train_x, self.train_y)), mode="r")
        self.r = qr[:, :-1]
        self.projected_y = qr[:, -1]

    def _matrix(self, rows, one_hot):
        if one_hot:
            design = build_benchmark(rows, self.centring)
        else:
            design = pd.concat(
                [build_terms(rows, self.centring), build_variants(rows, self.centring)], axis=1,
            )
        columns = [column for group in self.groups.values() for column in group]
        return np.column_stack((np.ones(len(rows)), design[columns].to_numpy()))

    def fit(self, terms: tuple[str, ...]) -> Fit:
        if any(parent not in terms for term in terms for parent in self.parents[term]):
            raise ValueError(f"terms violate hierarchy: {terms}")
        columns = ("intercept", *(column for term in terms for column in self.groups[term]))
        index = [self.positions[column] for column in columns]
        r = self.r[:, index]
        beta, _, rank, singular_values = np.linalg.lstsq(r, self.projected_y, rcond=self.n * np.finfo(float).eps)
        if rank != len(columns):
            raise ValueError(f"rank-deficient OLS design: {terms}")
        sse = np.sum((self.projected_y - r @ beta) ** 2)
        minus_2ll = self.n * (np.log(2 * np.pi * sse / self.n) + 1)
        k = rank + 1  # Regression coefficients, including intercept, plus residual variance.
        return Fit(
            terms, columns, beta, minus_2ll + 2 * k, minus_2ll + np.log(self.n) * k,
            1 - (sse / (self.n - rank)) / (self.tss / (self.n - 1)),
            np.sqrt(sse / (self.n - rank)), singular_values[0] / singular_values[-1],
        )

    def score(self, fit: Fit, *, training=False) -> dict[str, float]:
        index = [self.positions[column] for column in fit.columns]
        train_log = self.train_x[:, index] @ fit.beta
        actual_log = self.train_y
        actual = np.exp(actual_log)
        predicted_log = train_log
        if not training:
            actual = self.validation_price
            actual_log = np.log(actual)
            predicted_log = self.validation_x[:, index] @ fit.beta
        smearing = np.exp(self.train_y - train_log).mean()
        predicted = np.exp(predicted_log) * smearing
        return {
            "log_rmse": np.sqrt(np.mean((actual_log - predicted_log) ** 2)),
            **dollar_metrics(actual, predicted),
        }


def backward_search(design: LogPriceDesign, terms: tuple[str, ...], criterion: str) -> list[tuple[str | None, Fit]]:
    """Return the starting fit and every accepted term removal in order."""
    path = [(None, design.fit(terms))]
    while True:
        current = path[-1][1]
        required = {parent for term in current.terms for parent in design.parents[term]}
        candidates = [
            (term, design.fit(tuple(t for t in current.terms if t != term)))
            for term in current.terms if term not in required
        ]
        best = min(candidates, key=lambda item: getattr(item[1], criterion), default=None)
        if best is None or getattr(best[1], criterion) >= getattr(current, criterion):
            return path
        path.append(best)


def variant_adoption(designs: list[LogPriceDesign]) -> tuple[tuple[str, ...], list[dict]]:
    """Screen the three variants against the full score fit and recheck successful additions."""
    def scores(terms):
        return pd.DataFrame([design.score(design.fit(terms)) for design in designs])

    def compare(base, baseline, variant, phase):
        expanded = scores((*base, variant))
        changes = expanded[list(METRICS)] - baseline[list(METRICS)]
        mean = changes.mean()
        corrected_se = changes.std() * np.sqrt(1 / len(designs) + 1 / (N_FOLDS - 1))
        passed = (
            -mean["log_rmse"] > corrected_se["log_rmse"]
            and mean["rmse"] <= corrected_se["rmse"]
            and mean["mae"] <= corrected_se["mae"]
        )
        record = {
            "variant": variant, "phase": phase, "against_variants": " + ".join(base[len(SCORE_TERMS):]),
            "folds": len(designs), "log_rmse_gain": -mean["log_rmse"],
            "log_rmse_se": corrected_se["log_rmse"], "rmse_change": mean["rmse"],
            "rmse_se": corrected_se["rmse"], "mae_change": mean["mae"], "mae_se": corrected_se["mae"],
            "passes": bool(passed), "adopted": False,
        }
        return record, expanded

    baseline = scores(SCORE_TERMS)
    initial = [compare(SCORE_TERMS, baseline, variant, "Initial") for variant in VARIANTS]
    records = [record for record, _ in initial]
    adopted = ()
    for record, expanded in initial:
        if not record["passes"]:
            continue
        variant = record["variant"]
        if adopted:
            record, expanded = compare((*SCORE_TERMS, *adopted), baseline, variant, "Recheck")
            records.append(record)
        if record["passes"]:
            record["adopted"] = True
            adopted = (*adopted, variant)
            baseline = expanded
    return adopted, records


def _specifications(score, one_hot, adopted):
    """Fit the fixed benchmarks and produce both search paths for each encoding."""
    score_pool = (*SCORE_TERMS, *adopted)
    fits = {
        "Full score OLS": score.fit(SCORE_TERMS),
        "Full one-hot OLS": one_hot.fit(tuple(ONE_HOT_COLUMNS)),
        "Variant-augmented score OLS": score.fit(score_pool),
    }
    paths = {}
    for label, design, terms in (
        ("score", score, score_pool),
        ("one-hot", one_hot, tuple(ONE_HOT_COLUMNS)),
    ):
        for criterion in ("aic", "bic"):
            name = f"{criterion.upper()} {label} OLS"
            paths[name] = backward_search(design, terms, criterion)
            fits[name] = paths[name][-1][1]
    return fits, paths


def _path_rows(paths):
    return [
        {"model": model, "step": step, "removed": term, "aic": fit.aic, "bic": fit.bic,
         "terms": " + ".join(fit.terms), "coefficients": len(fit.columns)}
        for model, path in paths.items()
        for step, (term, fit) in enumerate(path)
    ]


def run_selection():
    """Compute the whole-sample candidates and leakage-safe outer validation scores."""
    if hashlib.sha256(EDA_HYPOTHESES.read_bytes()).hexdigest() != EDA_HYPOTHESES_SHA256:
        raise ValueError("the frozen variant rules differ from their recorded checksum")
    cv = ModelChoiceCV()
    partitions = list(cv.partitions())
    if len(partitions) != N_FOLDS * N_REPEATS:
        raise ValueError("the variant rule requires all 50 committed folds")
    score_designs = [LogPriceDesign(train, val) for _, _, train, val in partitions]
    adopted, overall_variants = variant_adoption(score_designs)
    rows = load_model_choice()
    fits, full_paths = _specifications(LogPriceDesign(rows), LogPriceDesign(rows, one_hot=True), adopted)

    fold_rows, fold_paths, inner_variants, inclusions = [], [], [], []
    for (repeat, fold, train, val), score in zip(partitions, score_designs, strict=True):
        one_hot = LogPriceDesign(train, val, one_hot=True)
        inner = [LogPriceDesign(a, b) for a, b in cv.inner_partitions(repeat, fold)]
        fold_adopted, variant_records = variant_adoption(inner)
        fold_fits, paths = _specifications(score, one_hot, fold_adopted)
        key = {"repeat": repeat, "fold": fold}
        inner_variants.extend({**key, **record} for record in variant_records)
        fold_paths.extend({**key, **record} for record in _path_rows(paths))
        for name, fit in fold_fits.items():
            design = one_hot if "one-hot" in name else score
            metrics = design.score(fit)
            training = design.score(fit, training=True)
            fold_rows.append({
                **key, "model": name, "listings": len(val), **metrics, "train_rmse": training["rmse"],
                "train_mae": training["mae"], "rmse_gap": metrics["rmse"] - training["rmse"],
                "mae_gap": metrics["mae"] - training["mae"],
            })
            inclusions.extend(
                {"model": name, "term": term, "included": term in fit.terms}
                for term in design.groups
            )

    frequencies = pd.DataFrame(inclusions).groupby(["model", "term"], sort=False)["included"].agg(
        folds_included="sum", total_folds="size", frequency="mean",
    ).reset_index()
    tables = {
        "fold_scores": pd.DataFrame(fold_rows),
        "search_paths": pd.DataFrame(_path_rows(full_paths)),
        "outer_search_paths": pd.DataFrame(fold_paths),
        "variant_checks": pd.DataFrame(overall_variants),
        "inner_variant_checks": pd.DataFrame(inner_variants),
        "term_frequencies": frequencies,
        "coefficients": pd.DataFrame(
            {"model": name, "column": column, "coefficient": value}
            for name, fit in fits.items() for column, value in zip(fit.columns, fit.beta, strict=True)
        ),
    }
    return fits, adopted, tables


def _table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


def selection_report(fits, adopted, tables) -> str:
    scores = tables["fold_scores"]
    by_model = {name: part.set_index(["repeat", "fold"]) for name, part in scores.groupby("model", sort=False)}
    lines = [
        "# Section 9 · Hierarchical AIC and BIC selection",
        "",
        "All likelihood comparisons use log price and the same model-choice listings within each fit. "
        "AIC and BIC count the intercept and residual variance. Coefficient counts include the "
        "intercept. Validation errors are in dollars, with Duan smearing learned inside each fit.",
        "",
        "Run `venv/bin/python -m src.selection` to reproduce this report, the ordered candidate "
        "specifications, and the detailed tables in `outputs/selection/`.",
        "",
        "## Planned variant checks",
        "",
        "Log RMSE uses the fitted log-price scale before smearing. A variant passes when its mean "
        "paired log RMSE gain exceeds one corrected standard error and its mean dollar RMSE and MAE "
        "increases stay within their respective corrected standard errors. Positive dollar changes "
        "indicate higher errors.",
        "",
    ]
    lines += _table([
        "Variant", "Comparison", "Log RMSE gain", "Corrected SE", "Dollar RMSE change",
        "Corrected SE", "Dollar MAE change", "Corrected SE", "Passes", "Adopted",
    ], [
        [r.variant, r.phase, f"{r.log_rmse_gain:+.6f}", f"{r.log_rmse_se:.6f}",
         f"{r.rmse_change:+.2f}", f"{r.rmse_se:.2f}", f"{r.mae_change:+.2f}", f"{r.mae_se:.2f}",
         "Yes" if r.passes else "No", "Yes" if r.adopted else "No"]
        for r in tables["variant_checks"].itertuples(index=False)
    ])
    lines += [
        f"Variants admitted to score-model search: {', '.join(adopted) or 'none'}.",
        "",
        "## Whole model-choice fit and outer validation",
        "",
        "The fit columns describe the candidates fitted on the full model-choice sample. Outer "
        "validation repeats variant checks and searches inside each outer training set, so the "
        "score for a selection procedure can include several formulas. The variant-augmented "
        "model keeps that fold's admitted pool intact. Fold variation is descriptive.",
        "",
    ]
    lines += _table([
        "Model", "Terms", "Coefficients", "AIC", "BIC", "Adjusted R²",
        "CV RMSE mean", "CV RMSE SD", "CV MAE mean", "CV R² mean", "Mean RMSE gap", "Mean MAE gap",
    ], [
        [name, len(fit.terms), len(fit.columns), f"{fit.aic:,.2f}", f"{fit.bic:,.2f}",
         f"{fit.adjusted_r2:.5f}", f"{by_model[name]['rmse'].mean():,.2f}", f"{by_model[name]['rmse'].std():,.2f}",
         f"{by_model[name]['mae'].mean():,.2f}", f"{by_model[name]['r2'].mean():.5f}",
         f"{by_model[name]['rmse_gap'].mean():+.2f}", f"{by_model[name]['mae_gap'].mean():+.2f}"]
        for name, fit in fits.items()
    ])
    lines += ["## Paired validation comparisons", "", "Differences are candidate minus reference. Lower RMSE and MAE are better.", ""]
    pairs = [
        ("Full one-hot OLS", "Full score OLS"),
        ("Variant-augmented score OLS", "Full score OLS"),
        ("AIC score OLS", "Full score OLS"), ("BIC score OLS", "Full score OLS"),
        ("AIC score OLS", "Variant-augmented score OLS"), ("BIC score OLS", "Variant-augmented score OLS"),
        ("AIC one-hot OLS", "Full one-hot OLS"), ("BIC one-hot OLS", "Full one-hot OLS"),
    ]
    paired_rows = []
    for candidate, reference in pairs:
        delta = by_model[candidate][["rmse", "mae"]] - by_model[reference][["rmse", "mae"]]
        paired_rows.append([
            candidate, reference, f"{delta['rmse'].mean():+.2f}", f"{delta['rmse'].std():.2f}",
            int((delta["rmse"] < 0).sum()), f"{delta['mae'].mean():+.2f}", int((delta["mae"] < 0).sum()),
        ])
    lines += _table(["Candidate", "Reference", "RMSE difference", "Difference SD", "RMSE folds improved",
                     "MAE difference", "MAE folds improved"], paired_rows)

    lines += ["## Whole-sample search paths", "", "The first entry in each path is its candidate pool.", ""]
    lines += _table(["Model", "Step", "Removed term", "Coefficients", "AIC", "BIC"], [
        [r.model, r.step, "—" if pd.isna(r.removed) else r.removed, r.coefficients, f"{r.aic:,.2f}", f"{r.bic:,.2f}"]
        for r in tables["search_paths"].itertuples(index=False)
    ])

    lines += ["## Selection frequency", "", "Counts show how many of the 50 outer fits retained each term.", ""]
    frequencies = tables["term_frequencies"]
    selected = ("AIC score OLS", "BIC score OLS", "AIC one-hot OLS", "BIC one-hot OLS")
    pivot = frequencies.pivot(index="term", columns="model", values="folds_included")
    term_order = dict.fromkeys((*SCORE_COLUMNS, *ONE_HOT_COLUMNS))
    lines += _table(["Term", *selected], [
        [term, *("—" if pd.isna(pivot.loc[term, name]) else int(pivot.loc[term, name]) for name in selected)]
        for term in term_order
    ])
    lines += ["## OLS fit diagnostics", "",
              "The condition number uses the unstandardised training design with its intercept.", ""]
    lines += _table(["Model", "Residual SD (log price)", "Condition number"], [
        [name, f"{fit.residual_sd:.5f}", f"{fit.condition_number:,.1f}"]
        for name, fit in fits.items()
    ])
    lines += [
        "The ordered candidate formulas are in [ols_selection_specs.json](ols_selection_specs.json). "
        "The working tables include coefficients, every outer-fold score, each accepted search step, "
        "and the variant checks in the grouped inner folds. The final choice follows diagnostics "
        "and stability analysis.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    fits, adopted, tables = run_selection()
    report = selection_report(fits, adopted, tables)
    specs = {
        "target": "log_price",
        "cleaning_version": "main",
        "source_sample": "model_choice",
        "admitted_score_variants": list(adopted),
        "models": {
            name: {
                "design": "one_hot" if "one-hot" in name else "variants",
                "terms": list(fit.terms),
                "columns": list(fit.columns[1:]),
                "intercept": True,
            }
            for name, fit in fits.items()
        },
    }
    SELECTION_OUTPUTS.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(SELECTION_OUTPUTS / f"{name}.csv", index=False)
    SELECTION_SPECS.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    SELECTION_REPORT.write_text(report, encoding="utf-8", newline="\n")
    print(f"Wrote {SELECTION_REPORT.relative_to(PROJECT_ROOT)} and {SELECTION_OUTPUTS.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
