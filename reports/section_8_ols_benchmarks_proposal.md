# Section 8 · OLS Benchmarks Proposal

## Decision and scope

Measure how much cut, color, clarity, and physical dimensions improve dollar-price predictions beyond carat alone. Use the 18,864 model-choice listings under the main cleaning policy and the same 50 grouped validation folds as Section 7.

The Section 7 log-price fit had lower MAE and RMSE in all 50 folds. For listings of 2.5 carats and above, its pooled RMSE was 16,172 dollars across 44 listings, compared with 4,296 dollars for the dollar-price fit. Carry both carat-only fits forward as references and check whether adding predictors helps in that band as well as overall.

## Proposed models

| Model | Target | Specification |
|---|---|---|
| Training mean | Price in dollars | Predict the mean price of the training listings for every validation listing. |
| Training median | Price in dollars | Predict the median price of the training listings for every validation listing. |
| Carat-only OLS | Price in dollars | Intercept and centred log(carat), as in Section 7. |
| Carat-only OLS | Log price | Intercept and centred log(carat), as in Section 7. Use as the reference for the feature comparisons below. |
| Carat plus quality OLS | Log price | Add centred linear scores for cut, color, and clarity. Four predictors. |
| Curved carat plus quality OLS | Log price | Add the squares of centred log(carat) and the three quality scores. Eight predictors. |
| Carat, quality, and dimensions OLS | Log price | Add log volume, length-to-width ratio, and the linear and quadratic terms for depth and table. Fourteen predictors. |
| Full candidate OLS | Log price | Add the three carat-by-quality interactions and the table-by-cut interaction. Eighteen predictors. |

The intermediate fits make each feature comparison interpretable. Compare the four-predictor fit with log-price carat-only OLS to measure the gain from linear quality scores. Then compare adjacent fits to measure the gains from curvature, dimensions, and interactions. Report the full candidate's gain over log-price carat-only OLS as well. These are predictive comparisons.

## Implementation and reporting

1. Reuse `ModelChoiceCV.evaluate()`, `price_pipeline()`, and the definitions in `src/terms.py`. Fit each model on four of the committed folds and score on the fifth, cycling through all folds in every repeat. Estimate the constants, feature centring, coefficients, and Duan smearing factors within each training fold. The significance and final test samples remain reserved for the locked analysis.
2. Produce one documented command and a report with per-fold dollar RMSE and MAE, validation R², and the mean and standard deviation of each metric across folds. Show paired changes on identical validation listings, including how often the larger model improves RMSE and MAE. Treat the spread across overlapping folds as descriptive.
3. Use the Section 7 carat bands to report pooled validation RMSE, MAE, mean signed residual (actual minus prediction), and unique listing counts. Highlight whether gains extend to the 2.5-and-above band and use its listing count when interpreting the results.

## Acceptance checks

- Every model produces 50 fold scores and one finite prediction per eligible listing per repeat. The scored listing IDs match across models and repeat listings of the same stone stay on the same side of each fold.
- On one fold, independently verify that the constant predictions equal the training mean and median and that the OLS models have the stated predictor counts with an intercept.
- The two carat-only fits reproduce the Section 7 fold scores. The full candidate uses the existing 18-term specification and satisfies the term hierarchy. Re-running the command reproduces the report.

Section 8 establishes fixed OLS benchmarks for the later AIC, BIC, one-hot, and regularization comparisons.

**Project references.** [Section 7 proposal](section_7_regression_pipeline_proposal.md), [Section 7 baseline report](carat_baseline.md), and [analysis plan](../ANALYSIS_PLAN.md) sections 3–6.
