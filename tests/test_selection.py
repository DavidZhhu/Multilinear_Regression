"""Independent likelihood and hierarchy checks for Section 9."""

import unittest

import numpy as np
import statsmodels.api as sm

from src.features import Centring, build_terms, build_variants
from src.selection import LogPriceDesign, SCORE_TERMS, backward_search
from src.validation import ModelChoiceCV


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cv = ModelChoiceCV()
        _, _, cls.train, cls.validation = next(cls.cv.partitions())

    def test_criteria_match_direct_ols_and_include_residual_variance(self):
        terms = (*SCORE_TERMS, "carat_steps")
        design = LogPriceDesign(self.train, self.validation)
        fitted = design.fit(terms)
        centring = Centring.fit(self.train)
        matrix = build_terms(self.train, centring).join(build_variants(self.train, centring).iloc[:, 1:5])
        direct = sm.OLS(np.log(self.train["price"]), sm.add_constant(matrix)).fit()
        np.testing.assert_allclose(fitted.beta, direct.params, atol=1e-10)
        self.assertAlmostEqual(fitted.aic, direct.aic + 2, places=7)
        self.assertAlmostEqual(fitted.bic, direct.bic + np.log(len(self.train)), places=7)
        self.assertAlmostEqual(fitted.adjusted_r2, direct.rsquared_adj, places=12)

    def test_backward_search_preserves_hierarchy_and_whole_dummy_groups(self):
        design = LogPriceDesign(self.train, one_hot=True)
        path = backward_search(design, tuple(design.groups), "bic")
        for removed, fit in path:
            for term in fit.terms:
                self.assertTrue(set(design.parents[term]).issubset(fit.terms))
            self.assertEqual(
                set(fit.columns[1:]), {column for term in fit.terms for column in design.groups[term]},
            )
            if removed is not None:
                self.assertNotIn(removed, fit.terms)
        self.assertTrue(all(later.bic < earlier.bic for (_, earlier), (_, later) in zip(path, path[1:])))

    def test_inner_selection_rows_exclude_outer_validation(self):
        seen = []
        for train, validation in self.cv.inner_partitions(0, 0):
            self.assertTrue(set(train["group_id"]).isdisjoint(validation["group_id"]))
            self.assertTrue(set(self.validation["group_id"]).isdisjoint(train["group_id"]))
            self.assertTrue(set(self.validation["group_id"]).isdisjoint(validation["group_id"]))
            seen.extend(validation.index)
        self.assertEqual(sorted(seen), sorted(self.train.index))
