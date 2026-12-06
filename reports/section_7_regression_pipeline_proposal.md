# Section 7 Regression Pipeline Development Proposal

# Decision and scope

Build the first reusable fit-and-score pipeline for diamond prices. Use it to answer a specific question: with the same carat predictor, does fitting price in dollars or fitting log price give better dollar-price predictions on validation listings?

The first deliverable is a reproducible comparison of two carat-only ordinary least squares (OLS) models, each with an intercept. Both use log(carat) as the only predictor. The first fits price in dollars, and the second fits natural log price. This holds the predictor and validation listings fixed so differences in error reflect the choice of target.

Use the current cleaning policy and retain plausible extremes, including large diamonds. Restrict this milestone to the model-choice sample. The significance and test samples are reserved for the locked analysis. The analysis plan uses log price for inference, regardless of how the dollar-price benchmark performs.

# Implementation

1. **Load the existing data and folds.** Use `load_model_choice()` and `load_cv_folds()`. For each of the ten repeats, train on four folds and score on the fifth, cycling through all five. Use the same 50 training and validation pairs for both models. Preserve each listing’s row ID for joining predictions and its stone ID for checking that no identified stone crosses the fold boundary.

2. **Connect the existing feature builders to a scikit-learn pipeline.** Learn centring on training rows with `Centring.fit()` and apply the same values to the validation rows. Use the centred log-carat column for the first comparison. On one fold, verify that the pipeline can also build the 18-column score design and 46-column one-hot design with the planned terms and interactions. This prepares the later models while keeping the first comparison focused on the two carat baselines.

3. **Convert log predictions to dollars within each fold.** Fit the log model, calculate its training residuals, and take the mean of their exponentials as Duan’s smearing factor. Multiply each exponentiated validation prediction by that factor. The dollar-price OLS model already predicts in dollars.

4. **Save a reproducible baseline report.** Provide one documented command, a fold-by-fold table with dollar MAE and RMSE for both models, and a short report with mean scores, their spread across folds, and paired score differences. Include MAE, RMSE and mean signed residual by carat band, with unique listing counts. Use the carat bands already shown in Section 5, including 2.5 carats and above.

# Validation and acceptance

- Every eligible model-choice listing receives exactly one validation prediction per repeat from each model. Both models score identical listing IDs, and no identified stone appears on both sides of a fold.

- Changing validation prices leaves the fitted parameters, centring, smearing factor and predictions unchanged. Re-running on the committed folds reproduces the scores.

- Both variants produce finite dollar predictions and the report shows whether any improvement is consistent across folds or concentrated in particular carat bands. The large-diamond results include sample counts so their precision can be judged.

Once the scoring path works, extend it in Section 8 to the mean and median benchmarks, carat-plus-quality OLS, and full candidate OLS. Use the same folds and dollar metrics to measure what each added feature group contributes.

**Project references.** Project guide §§6.4, 7.1–7.4 and 8.1 (PDF pages 8–9), `ANALYSIS_PLAN.md` §§3–6, `src/features.py`, and `reports/eda.md` §6.
