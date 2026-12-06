"""Integration checks for the Section 7 pipeline on the committed model-choice folds."""

import unittest
from unittest.mock import patch

import numpy as np
from pandas.testing import assert_frame_equal, assert_series_equal
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from src.data import load_cv_folds, load_model_choice
from src.features import build_benchmark, build_terms
from src.validation import ModelChoiceCV, price_pipeline


class CaratBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = load_model_choice()
        membership = load_cv_folds().loc[rows.index, "repeat_0"]
        cls.train = rows.loc[membership != 0]
        cls.validation = rows.loc[membership == 0]

    def test_pipeline_builds_both_planned_designs(self):
        for design, width, builder in (
            ("scores", 18, build_terms),
            ("one_hot", 46, build_benchmark),
        ):
            with self.subTest(design=design):
                pipeline = price_pipeline(LinearRegression(), design=design)[:-1]
                pipeline.fit(self.train)
                centring = pipeline.named_steps["features"].centring_
                self.assertAlmostEqual(centring.log_carat, np.log(self.train["carat"]).mean())
                matrix = pipeline.transform(self.validation)
                self.assertEqual(matrix.shape, (len(self.validation), width))
                assert_frame_equal(matrix, builder(self.validation, centring))

    def test_outer_validation_prices_do_not_change_the_first_fold_fit(self):
        class RecordingPipeline(Pipeline):
            first_fit = None

            def fit(self, X, y, **params):
                super().fit(X, y, **params)
                if type(self).first_fit is None:
                    type(self).first_fit = self
                return self

        cv = ModelChoiceCV()
        changed_rows = cv._rows.copy()
        changed_rows.loc[self.validation.index, "price"] *= 2
        self.assertTrue(set(self.train["group_id"]).isdisjoint(self.validation["group_id"]))

        for log_price in (False, True):
            with self.subTest(log_price=log_price):
                pipeline = RecordingPipeline(price_pipeline(
                    LinearRegression(), columns=("log_carat_c",), log_price=log_price,
                ).steps)
                RecordingPipeline.first_fit = None
                before, _ = cv.evaluate(pipeline)
                original = RecordingPipeline.first_fit
                RecordingPipeline.first_fit = None
                with patch.object(cv, "_rows", changed_rows):
                    after, _ = cv.evaluate(pipeline)
                modified = RecordingPipeline.first_fit

                before = before.query("repeat == 0 and fold == 0").set_index("row_id")
                after = after.query("repeat == 0 and fold == 0").set_index("row_id")
                assert_series_equal(before["predicted"], after["predicted"])
                np.testing.assert_array_equal(after["actual"], 2 * before["actual"])
                self.assertEqual(
                    original.named_steps["features"].centring_,
                    modified.named_steps["features"].centring_,
                )
                original_price = original.named_steps["price"]
                modified_price = modified.named_steps["price"]
                np.testing.assert_array_equal(
                    original_price.regressor_.coef_, modified_price.regressor_.coef_,
                )
                self.assertEqual(original_price.regressor_.intercept_, modified_price.regressor_.intercept_)
                self.assertEqual(original_price.smearing_, modified_price.smearing_)
                np.testing.assert_array_equal(original_price.regressor_.feature_names_in_, ["log_carat_c"])

                x_train = np.log(self.train["carat"].to_numpy())
                x_validation = np.log(self.validation["carat"].to_numpy()) - x_train.mean()
                x_train -= x_train.mean()
                y_train = self.train["price"].to_numpy()
                if log_price:
                    y_train = np.log(y_train)
                slope = x_train @ (y_train - y_train.mean()) / (x_train @ x_train)
                expected = y_train.mean() + slope * x_validation
                if log_price:
                    smearing = np.exp(y_train - y_train.mean() - slope * x_train).mean()
                    self.assertAlmostEqual(original_price.smearing_, smearing)
                    expected = np.exp(expected) * smearing
                np.testing.assert_allclose(before["predicted"], expected, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
