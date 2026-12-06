# Stage 9 · AIC and BIC selection

All three predeclared variants passed the adoption rule. The score-model search admitted cubic log carat, the grouped carat-step indicators, and the clarity-by-color interaction. The one-hot models were evaluated on the same folds.

![Mean outer-fold RMSE fell from USD 907 for the original score model to about USD 669 after admitting the variants. AIC and BIC removed two and three coefficients respectively from the augmented score model, with almost identical validation error.](figures/09_ols_selection.png)

- **The variants accounted for the improvement.** The augmented score model reached USD 668.50 mean outer-fold RMSE, down from USD 906.56 for the original score model. The full one-hot model reached USD 817.00.
- **The two score searches performed similarly.** AIC retained 19 terms with 23 coefficients and reached USD 668.77 mean RMSE. BIC retained 18 terms with 22 coefficients and reached USD 668.78. Counts include the intercept among coefficients.
- **The formulas are candidates for the next stages.** Each outer validation score came from variant checks and term selection run inside that fold’s training rows.

**Sources.** [Section 9 selection report](../reports/ols_selection.md) · [Exact candidate formulas](../reports/ols_selection_specs.json) · [Decision log](../DECISIONS.md)
