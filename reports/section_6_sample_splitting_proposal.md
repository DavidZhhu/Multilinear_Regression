# Section 6 Sample Splitting and Validation Proposal

# Proposed design

Use the project’s existing 35% model-choice, 35% significance and 30% test split. This reserves 30% for the final test, as recommended in guide §6.1, and allocates half of the remaining 70% to the independent inference sample. The assignments are already committed and reproducible. Keep repeat listings of the same identified stone together so related listings cannot cross between training and validation.

The split balances ten bands based on each stone group’s mean log price. These bands are used for allocation only. The current cleaning policy leaves 18,864 model-choice listings, 18,864 significance listings and 16,173 test listings.

# How to use each sample

- **Model choice (35%).** Use the existing five group-aware folds across ten repeats to compare fixed specifications on identical validation listings. For Ridge, Lasso and Elastic Net, use five inner folds within each outer training set to tune `alpha` and, for Elastic Net, `l1_ratio`. Keep outer validation rows out of preprocessing, feature selection and tuning. Use outer-fold scores to estimate generalisation.

- **Significance (35%).** Once the specification is locked, fit it on this sample for coefficient and block tests, clustering standard errors by stone and reporting HC3 alongside them.

- **Final test (30%).** Once model choices and settings are locked, refit the six planned comparison models on the model-choice and significance samples together. Score them once on the test sample, reporting RMSE and MAE in dollars and R². Report errors by carat band as an additional diagnostic and show the number of listings in each band.

# Checks before model fitting

1. **Verify the split.** Reproduce the committed assignments and confirm that no identified stone crosses samples or folds. Check balance in price, carat and cut, color and clarity distributions. The split report documents these checks.

2. **Put preprocessing and the estimator in one scikit-learn pipeline.** Fit any encoders, imputers, scalers, centring and learned cleaning thresholds on the training partition of each fit. Run any data-driven feature selection within the training partition too. Learn the log-to-dollar adjustment from training residuals. Keep plausible extremes, including large diamonds. For any additional cleaning sensitivity check, compare fits on the same validation rows.

3. **Lock decisions before opening either held-out sample.** Record the model specification, tuning settings and adopted cleaning rules. Report outer validation or held-out R² as evidence of generalisation. Use final test residuals for reporting only, after the transformations, exclusions and regularisation settings have been frozen.

**Project references.** Project guide, §6.1–6.4 (PDF pages 7–8), `ANALYSIS_PLAN.md` §§2–4, `reports/sample_split.md` §§3–5, and `reports/eda.md` §6.
