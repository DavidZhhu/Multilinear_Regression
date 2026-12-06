"""Grouped model-choice validation and dollar-price scoring (guide section 6)."""

from functools import cached_property

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.clean import keep_mask
from src.config import CARAT_BANDS
from src.data import load_cv_folds, load_flagged, load_model_choice
from src.features import Centring, build_benchmark, build_terms, build_variants
from src.split import N_FOLDS, N_REPEATS, fold_columns, inner_folds, price_bands, unit_table


class DiamondFeatures(TransformerMixin, BaseEstimator):
    """Build the planned features using the current fit's training means."""

    def __init__(self, design="scores", columns=None):
        self.design = design
        self.columns = columns

    def fit(self, X, y=None):
        self.centring_ = Centring.fit(X)
        return self

    def transform(self, X):
        check_is_fitted(self, "centring_")
        if self.design == "scores":
            matrix = build_terms(X, self.centring_)
        elif self.design == "one_hot":
            matrix = build_benchmark(X, self.centring_)
        elif self.design == "variants":
            matrix = pd.concat(
                [build_terms(X, self.centring_), build_variants(X, self.centring_)], axis=1
            )
        else:
            raise ValueError(f"unknown diamond feature design {self.design!r}")
        return matrix if self.columns is None else matrix.loc[:, list(self.columns)]


class DollarRegressor(RegressorMixin, BaseEstimator):
    """Fit in dollars or log dollars and always predict in dollars."""

    def __init__(self, regressor, log_price=True):
        self.regressor = regressor
        self.log_price = log_price

    def fit(self, X, y):
        target = np.asarray(y, dtype=float)
        if not np.isfinite(target).all() or (target <= 0).any():
            raise ValueError("training prices must be finite and positive")
        if self.log_price:
            target = np.log(target)
        self.regressor_ = clone(self.regressor).fit(X, target)
        self.smearing_ = 1.0
        if self.log_price:
            residuals = target - self.regressor_.predict(X)
            self.smearing_ = float(np.exp(residuals).mean())
        return self

    def predict(self, X):
        check_is_fitted(self, "regressor_")
        predictions = self.regressor_.predict(X)
        if self.log_price:
            predictions = np.exp(predictions) * self.smearing_
        if not np.isfinite(predictions).all():
            raise ValueError("model produced non-finite dollar predictions")
        return predictions


def price_pipeline(
    regressor, *, design="scores", columns=None, log_price=True,
    preprocess="passthrough", select="passthrough",
) -> Pipeline:
    """Wrap feature construction, optional scaling/selection, and a regressor in one fit."""
    return Pipeline([
        ("features", DiamondFeatures(design=design, columns=columns)),
        ("preprocess", preprocess),
        ("select", select),
        ("price", DollarRegressor(regressor, log_price=log_price)),
    ])


def dollar_metrics(actual, predicted) -> dict[str, float]:
    return {
        "rmse": root_mean_squared_error(actual, predicted),
        "mae": mean_absolute_error(actual, predicted),
        "r2": r2_score(actual, predicted),
    }


def carat_band_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Dollar errors, mean actual minus predicted, and unique listings by carat band.

    Input has row_id, carat, actual and predicted columns. For repeated CV the error
    summaries include every validation prediction, while counts use unique row IDs.
    """
    bands = pd.cut(predictions["carat"], CARAT_BANDS, right=False)
    residual = predictions["actual"] - predictions["predicted"]
    errors = predictions.assign(
        squared_error=residual ** 2,
        absolute_error=residual.abs(),
        residual=residual,
    )
    result = errors.groupby(bands, observed=False).agg(
        listings=("row_id", "nunique"),
        rmse=("squared_error", "mean"),
        mae=("absolute_error", "mean"),
        mean_residual=("residual", "mean"),
    )
    result["rmse"] = np.sqrt(result["rmse"])
    return result


class ModelChoiceCV:
    """Use fixed outer folds and draw each inner split from its outer training groups."""

    def __init__(self):
        self._rows = load_model_choice(version=None)
        self._folds = load_cv_folds()
        if not self._folds["group_id"].equals(self._rows["group_id"]):
            raise ValueError("CV group IDs differ from the model-choice group IDs")

    @cached_property
    def _inner_strata(self) -> tuple[pd.DataFrame, pd.Series]:
        # Reproduce the original strata only for allocating inner folds.
        units = unit_table(load_flagged())
        return units.loc[self._rows["group_id"].unique()], price_bands(units)

    def _outer_folds(self):
        for repeat, column in enumerate(fold_columns()):
            membership = self._folds[column]
            if set(membership) != set(range(N_FOLDS)):
                raise ValueError(f"{column} must contain all {N_FOLDS} folds")
            for fold in range(N_FOLDS):
                validation = membership == fold
                yield repeat, fold, ~validation, validation

    def _inner_splits(self, rows, repeat, fold, fit_mask, score_mask):
        groups = rows["group_id"]
        units, bands = self._inner_strata
        assignment = inner_folds(groups, units, bands, repeat, fold)
        membership = groups.map(assignment).to_numpy()
        splits = []
        for inner in range(N_FOLDS):
            train = np.flatnonzero((membership != inner) & fit_mask)
            validation = np.flatnonzero((membership == inner) & score_mask)
            if not train.size or not validation.size:
                raise ValueError(f"empty inner fit or validation partition at {repeat}/{fold}/{inner}")
            if set(groups.iloc[train]) & set(groups.iloc[validation]):
                raise ValueError(f"a group crosses inner fold {repeat}/{fold}/{inner}")
            splits.append((train, validation))
        return splits

    def check_nested_folds(self) -> int:
        """Verify inner-fold group isolation and coverage without fitting any models."""
        eligible = keep_mask(self._rows, "main")
        count = 0
        for repeat, fold, outer_train, _ in self._outer_folds():
            rows = self._rows.loc[outer_train]
            keep = eligible.loc[rows.index].to_numpy()
            splits = self._inner_splits(rows, repeat, fold, keep, keep)
            validation = np.concatenate([part for _, part in splits])
            if not np.array_equal(np.sort(validation), np.flatnonzero(keep)):
                raise ValueError(f"inner folds at {repeat}/{fold} do not cover the eligible rows once")
            count += len(splits)
        return count

    def partitions(self):
        """Yield repeat, fold, and the main-policy outer training and validation rows."""
        rows = self._rows.loc[keep_mask(self._rows, "main")]
        for repeat, fold, train, validation in self._outer_folds():
            yield repeat, fold, rows.loc[train], rows.loc[validation]

    def inner_partitions(self, repeat: int, fold: int):
        """Yield the main-policy inner partitions for the given outer training split."""
        rows = self._rows.loc[self._folds[fold_columns()[repeat]] != fold]
        keep = keep_mask(rows, "main").to_numpy()
        for train, validation in self._inner_splits(rows, repeat, fold, keep, keep):
            yield rows.iloc[train], rows.iloc[validation]

    def evaluate(
        self, estimator, *, param_grid=None, validation_version="main", training_version=None,
        fold_diagnostics=None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return listing predictions and fold scores, with inner-selected parameters if tuned.

        Estimators predict dollars. A parameter grid triggers five-fold inner tuning by dollar
        RMSE, with a fresh fit on the eligible outer training rows. Use the same validation
        version and vary the training version to compare cleaning policies on identical rows.
        A diagnostics callable can add scores from the fitted model, training data, and
        validation actuals and predictions.
        """
        rows = self._rows
        scoring = keep_mask(rows, validation_version)
        training = keep_mask(rows, validation_version if training_version is None else training_version)
        features = rows[[
            "carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z",
        ]]
        price = rows["price"]
        predictions = []
        scores = []

        for repeat, fold, outer_train, outer_validation in self._outer_folds():
            fit_rows = outer_train & training
            score_rows = outer_validation & scoring
            model = clone(estimator)
            params = {}
            if param_grid is not None:
                outer_rows = rows.loc[outer_train]
                splits = self._inner_splits(
                    outer_rows, repeat, fold,
                    training.loc[outer_rows.index].to_numpy(),
                    scoring.loc[outer_rows.index].to_numpy(),
                )
                search = GridSearchCV(
                    model, param_grid, cv=splits, scoring="neg_root_mean_squared_error",
                    refit=False, error_score="raise",
                )
                search.fit(features.loc[outer_train], price.loc[outer_train])
                params = search.best_params_
                model.set_params(**params)

            train_x, train_y = features.loc[fit_rows], price.loc[fit_rows]
            model.fit(train_x, train_y)
            actual = price.loc[score_rows]
            predicted = model.predict(features.loc[score_rows])
            diagnostics = (
                fold_diagnostics(model, train_x, train_y, actual, predicted)
                if fold_diagnostics is not None else {}
            )
            predictions.append(pd.DataFrame({
                "repeat": repeat, "fold": fold, "row_id": actual.index,
                "group_id": rows.loc[score_rows, "group_id"].to_numpy(),
                "carat": rows.loc[score_rows, "carat"].to_numpy(),
                "actual": actual.to_numpy(), "predicted": predicted,
            }))
            scores.append({
                "repeat": repeat, "fold": fold, "listings": len(actual),
                **dollar_metrics(actual, predicted), "params": params, **diagnostics,
            })

        predictions = pd.concat(predictions, ignore_index=True)
        expected = pd.MultiIndex.from_product(
            [range(N_REPEATS), rows.index[scoring]], names=["repeat", "row_id"],
        )
        scored = pd.MultiIndex.from_frame(predictions[["repeat", "row_id"]])
        if not scored.sort_values().equals(expected.sort_values()):
            raise ValueError("each eligible listing must be scored exactly once per repeat")
        return predictions, pd.DataFrame(scores)


if __name__ == "__main__":
    count = ModelChoiceCV().check_nested_folds()
    print(f"Verified {count} inner folds across the committed outer folds.")
