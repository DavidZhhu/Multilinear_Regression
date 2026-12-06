# Proposals for Sections 9–15

Complete the [Section 8 benchmark ladder](section_8_ols_benchmarks_proposal.md) first. Before using it for model selection, add any remaining guide §8 outputs, including training and validation gaps, fold percentiles, median absolute error, log-scale error where defined, and error breakdowns by price, grade, and flag status. Keep the established carat bands alongside the guide’s carat quintiles.

Use the committed model-choice rows and grouped folds for Sections 9–12. Record any changes supported by those results in [DECISIONS.md](../DECISIONS.md). Complete the specification lock described in Section 14 before either held-out analysis begins. Section 13 then uses the significance sample, and Section 14 finishes with a single scored test pass.

## 9. AIC, BIC, and feature selection

Start with the full 18-term score model. Fit the 46-column one-hot benchmark on the same log-price rows and compare AIC, BIC, adjusted R², term and coefficient counts, and paired validation errors. Treat each set of related dummy columns as one term.

Test the three planned variants in order: cubic log carat, the four carat step indicators as a group, and clarity × color. Apply the [fixed adoption rule](eda_hypotheses.md#6-variants-named-now) using paired log RMSE gains and dollar RMSE and MAE checks with the corrected standard error. Record the evidence and decision for each variant.

Run separate backward searches for AIC and BIC. At each step, evaluate hierarchy-preserving removals, accept the removal with the largest improvement, and break ties by the recorded term order. Stop when the criterion no longer improves. To estimate the performance of the full selection process, repeat variant adoption on grouped inner folds and run the search inside each outer training partition. Use the fixed 50-fold adoption rule for the whole model-choice sample and save its exact selected specifications for the final refits.

**Deliverable.** A comparison table, both search paths, variant decisions, fold-by-fold validation errors, and term inclusion frequencies. Verify that every retained interaction or polynomial has its required main effects and that every information-criterion comparison uses the same target and listings.

## 10. OLS assumptions and diagnostics

Diagnose the full and shortlisted OLS fits on model-choice data. Use residual-versus-fitted and partial-residual plots with Ramsey RESET for specification, residual spread and Breusch–Pagan for heteroscedasticity, and Q–Q plots, residual histograms and Jarque–Bera for tail behaviour. Report VIFs and a condition number with the scaling convention stated. Examine log carat and log volume together because their near-collinearity can make individual coefficients unstable.

Review studentised residuals, leverage, Cook’s distance, DFFITS and DFBETAS alongside the existing quality flags. Inspect large diamonds and the flagged carat-to-volume mismatch in the model-choice sample. Retain plausible extremes in the primary fit and quantify influence via matched validation sensitivity fits. Route diagnostic-driven term proposals through the predeclared variant rule and label them post hoc.

**Deliverable.** A diagnostic summary with plots, a traceable table of flagged listings, and a record of which findings affected the specification.

## 11. Ridge, Lasso, and Elastic Net

Use the engineered score predictors and grouped outer folds from the OLS comparison. Standardise every design column within each training fit and leave the intercept unpenalised. Use five grouped inner folds to tune `alpha` and, for Elastic Net, `l1_ratio` by mean dollar RMSE. Freeze and record the grids before running the outer comparison. Start with log-spaced penalties that cover both weak and strong shrinkage. Define any grid expansion in advance using inner-fold results only.

Refit the chosen settings on each outer training partition and score its held-out fold. Fit centring, scaling, and dollar retransformation anew inside each fit. Use a separate tuning run on the entire model-choice sample to obtain the settings for the final locked refits.

**Deliverable.** Paired OLS and regularisation scores, train–validation gaps, tuning curves, an Elastic Net error grid, coefficient paths, convergence checks, and counts of non-zero coefficients.

## 12. Model stability

Use the 50 outer fits to compare error dispersion, standardised coefficient signs and magnitudes, term inclusion, hyperparameters, and residual patterns. Report medians and percentile ranges alongside means and standard deviations. Include learning curves built from progressively larger grouped training subsets, keeping validation listings fixed.

Run at least 500 seeded bootstrap draws at stone level. Carry all listings for a drawn stone together and keep repeated copies of that stone together during any tuning split. Repeat selection and tuning within each draw for procedures that use them. Summarise inclusion and sign frequencies and percentile intervals for coefficients and representative predictions.

Compare the planned cleaning and specification sensitivities on identical validation listings. These include keeping non-impossible rows, dropping exact copies, training-only winsorisation, training-only influence exclusions, a dollar target, and one-hot grades. Report subgroup error and bias by carat, price, and grade with unique listing counts and stone-level uncertainty where reported.

**Deliverable.** A stability scorecard, bootstrap summaries, sensitivity tables, subgroup plots and learning curves. Identify conclusions that depend on a handful of stones or a particular specification.

## 13. Independent inference

After locking the explanatory formula and hypothesis families, fit that log-price OLS specification once on the significance sample. Report the overall robust Wald test, individual coefficient estimates, and joint tests for the retained feature blocks. Use stone-clustered covariance as the primary estimate and report HC3 beside it. Apply Holm separately to the planned block tests and slope tests. Label any new tests exploratory and apply Benjamini–Hochberg within their own family.

Calculate realistic percent and dollar contrasts for the reference diamond in the analysis plan. Update the squares and interactions along with the underlying predictor, and scale the dimensions together when changing carat. Report confidence intervals and compare them with the selection-aware bootstrap summaries.

**Deliverable.** A significance table with raw and adjusted p-values, confidence intervals, and practical effects. Keep prediction performance and conditional associations distinct in the interpretation.

## 14. Final selection, test, and model card

Use model-choice results to select the prediction model and the explanatory OLS specification. Use paired outer-fold dollar RMSE and a one-standard-error rule to favour simpler competitive models, with stability and diagnostics informing the choice. Record the exact term order, encoding, cleaning policy, transformations, tuning settings, and inference families before opening either held-out analysis.

After the lock, refit full OLS, AIC-selected OLS, BIC-selected OLS, Ridge, Lasso, and Elastic Net on model choice plus significance. Evaluate all six in one test pass. Publish overall RMSE, MAE and R², error by carat band with counts, and the position of the test errors relative to the outer-CV distribution. The final comparison records the choice made before testing.

**Deliverable.** A dated specification lock, the six-model comparison matrix, saved preprocessing and model parameters, and a model card covering data, performance, stability, observational limitations, and intended use.

## 15. Close-out and reproducibility

Assemble a technical report that answers the original research questions and links to the audit, benchmark ladder, selection results, diagnostics, stability tables, independent inference, and model card. Map the outputs to the guide’s marking rubric. Verify the documented commands in a clean environment and reproduce sample predictions from the saved fitted objects. Use saved test outputs for report verification so the final test remains a single scored pass.

**Deliverable.** The report and model card, a reproducibility guide, and a checklist linking each required figure, table, command, and decision to its evidence.

**Sources.** The body of the project specification, §§8–15, PDF pages 9–19, and the [project analysis plan](../ANALYSIS_PLAN.md).
