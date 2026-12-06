"""Section 8 acceptance checks on the committed folds."""

import unittest

import numpy as np
from pandas.testing import assert_frame_equal

from src.baseline import compare_carat_baselines
from src.benchmarks import benchmark_estimators, evaluate_benchmarks
from src.data import load_cv_folds, load_model_choice


class BenchmarkTests(unittest.TestCase):
    def test_constants_and_ols_designs_on_first_fold(self):
        rows = load_model_choice()
        fold = load_cv_folds().loc[rows.index, "repeat_0"]
        train = rows.loc[fold != 0]
        validation = rows.loc[fold == 0]
        self.assertTrue(set(train["group_id"]).isdisjoint(validation["group_id"]))
        counts = []
        for name, terms, model in benchmark_estimators():
            with self.subTest(model=name):
                model.fit(train.drop(columns="price"), train["price"])
                x = validation.drop(columns="price")
                counts.append(len(terms))
                if not terms:
                    expected = train["price"].mean() if name == "Training mean" else train["price"].median()
                    np.testing.assert_allclose(model.predict(x), expected)
                else:
                    ols = model.named_steps["price"].regressor_
                    self.assertTrue(ols.fit_intercept)
                    self.assertEqual(len(ols.coef_), len(terms))
                    np.testing.assert_array_equal(ols.feature_names_in_, list(terms))
        self.assertEqual(counts, [0, 0, 1, 1, 4, 8, 14, 18])

    def test_ladder_reproduces_both_section_7_fold_scores(self):
        scores, subgroups = evaluate_benchmarks()
        _, section_7 = compare_carat_baselines()
        self.assertEqual(scores.groupby("model").size().tolist(), [50] * 8)
        for scale, name in (("dollar", "Carat-only OLS (dollars)"), ("log", "Carat-only OLS (log)")):
            columns = ["repeat", "fold", "listings", "mae", "rmse"]
            expected = section_7.rename(columns={f"mae_{scale}": "mae", f"rmse_{scale}": "rmse"})
            actual = scores.loc[scores["model"] == name, columns].reset_index(drop=True)
            assert_frame_equal(actual, expected[columns], check_exact=True)
        largest = subgroups.loc[
            (subgroups["subgroup"] == "Carat band") & (subgroups["level"] == "2.5 and above")
        ]
        self.assertEqual(len(largest), 8)
        self.assertTrue((largest["listings"] == 44).all())
        self.assertTrue((largest["predictions"] == 440).all())
