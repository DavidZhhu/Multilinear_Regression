"""Check Section 10's influence formulas and fold-local sensitivity fit."""

import json
import unittest

import numpy as np
import pandas as pd

from src.config import SELECTION_SPECS
from src.diagnostics import _design, _features, _fit, _training_influence_refit, influence_measures
from src.validation import ModelChoiceCV


class DiagnosticsTests(unittest.TestCase):
    def test_influence_matches_explicit_case_deletion(self):
        x = np.linspace(-2, 2, 24)
        matrix = pd.DataFrame({"const": 1.0, "x": x, "x_sq": x**2})
        y = pd.Series(1 + 2 * x + 0.4 * x**2 + 0.1 * np.sin(5 * x))
        fit = _fit(matrix, y)
        result = influence_measures(fit)
        reference = fit.get_influence()
        for column, expected in (
            ("leverage", reference.hat_matrix_diag),
            ("studentized_external", reference.resid_studentized_external),
            ("cooks_d", reference.cooks_distance[0]),
            ("dffits", reference.dffits[0]),
        ):
            np.testing.assert_allclose(result[column], expected, atol=1e-10)
        largest = np.argmax(np.abs(reference.dfbetas), axis=1)
        np.testing.assert_allclose(result["largest_dfbeta"], reference.dfbetas[np.arange(len(x)), largest], atol=1e-10)
        np.testing.assert_array_equal(result["largest_dfbeta_term"], matrix.columns[largest])

    def test_cook_refit_does_not_learn_from_validation_prices(self):
        _, _, train, validation = next(ModelChoiceCV().partitions())
        spec = json.loads(SELECTION_SPECS.read_text())["models"]["BIC score OLS"]
        features = _features(spec).fit(train)
        fit = _fit(_design(features, train), np.log(train["price"]))
        base, count = _training_influence_refit(fit, train, spec, validation)
        changed, count_after = _training_influence_refit(
            fit, train, spec, validation.assign(price=validation["price"] * 2),
        )
        self.assertGreater(count, 0)
        self.assertEqual(count, count_after)
        self.assertEqual(len(base), len(validation))
        np.testing.assert_array_equal(base, changed)
