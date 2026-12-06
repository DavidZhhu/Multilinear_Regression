# Diamond Price Outlier Removal Proposal

# Recommendation

Add a conservative outlier filter before feature construction and model fitting. Keep the existing exclusions for invalid records, then exclude listings whose measurements disagree strongly enough to trigger both of the project’s existing outlier checks on the same consistency ratio. Keep the current cleaning policy as a comparison so we can measure what the additional filter changes.

The current audit excludes 39 of 53,940 raw listings: 20 with nonpositive dimensions and 19 with severely inconsistent measurements. The existing statistical screen flags unusual values for review. This proposal gives those flags a specific role in deciding which additional rows to leave out.

# Identification and removal rules

1. **Apply the existing data-quality rules first.** Use the current `main` cleaning policy as the starting sample. Preserve the source rows, their `row_id` and `group_id`, and the committed sample and fold assignments.

2. **Reuse the existing outlier screen.** Flag values beyond ±3.5 on the modified z-score or outside the outer Tukey fences (Q1 − 3 × IQR and Q3 + 3 × IQR). Use the project’s existing `fit_extreme_cutoffs()` and `flag_extremes()` functions so the audit and the model use the same definitions.

3. **Exclude a listing when both checks flag the same consistency ratio.** Apply this rule to either of two ratios: mean diameter divided by measured depth, `(x + y) / (2z)`, or recorded carat divided by the estimate from the three dimensions, `carat / (0.0061 × x × y × z)`. A single flag remains a review flag. Extreme carat, dimensions, depth percentage, table percentage and length-to-width ratio also remain review flags. This keeps unusually large but internally consistent stones eligible. Both removal ratios are invariant to swapping x and y, so repeat listings with the same measurements receive the same decision.

4. **Keep price out of this filter.** Use large residuals and Cook’s distance for model diagnostics and a separately reported sensitivity analysis. Those diagnostics depend on the fitted model, and using them to clean validation or test rows would alter the error being measured.

# Validation and reporting

**Cross-validation.** In each training fold, including inner folds for tuning, estimate the cut-offs from that fold’s eligible training rows. Apply the filter before fitting feature transformations or the model. Apply the same cut-offs to tag validation rows and score both the filtered-fit and current-policy models on the same validation rows that pass basic data-quality checks. Also report error and coverage for the subset that passes the extra filter.

**Locked analysis.** Estimate final cleaning cut-offs on the model-choice sample and freeze them before opening the significance or test samples. Apply the frozen rule to define the inference sample and to filter the combined training rows for the final prediction fits. At the single final test pass, report dollar MAE and RMSE on the full eligible test sample, plus coverage and performance on the subset passing the extra filter.

**Audit and compare.** Record each excluded listing’s `row_id`, `group_id`, ratio, value, cut-offs and reason. Report unique listings and stones removed, overall and by carat band and quality grade, so overlapping flags count only once. Compare out-of-fold errors overall and by carat band, and check whether the filter materially shifts coefficient estimates. Run this audit on the model-choice sample before moving on, and record the adopted rule in the analysis plan and decision log before using either held-out sample.

**Project references.** Analysis plan §2, `src/clean.py`, `reports/data_audit.md` §6, and `reports/eda.md` §§2 and 6.
