# Stage 10 · OLS diagnostics and influence

The seven Section 9 formulas were checked for specification error, changing residual variance, heavy tails, collinearity, and influential listings.

![Nine diagnostic panels for BIC score OLS, including changing residual spread, heavy tails in the normal Q–Q plot, Cook influence, and partial residuals for the retained physical predictors.](../reports/figures/diagnostics/bic_score_ols.png)

- **Size coefficients are difficult to separate.** Log carat and log volume correlated at **0.99939**. In BIC score OLS, their VIFs were about 1,169 and 1,148.
- **The influence screen raised validation RMSE.** The BIC score model went from **USD 668.31** to **USD 678.89** after high-Cook listings were excluded from training. All seven models had higher mean RMSE under the screen.
- **The dollar-target comparison had a different trade-off.** BIC score OLS fitted directly in dollars reached **USD 796.65** mean overall RMSE. In the 44-listing band at 2.5 carats and above, pooled RMSE was USD 3,386.27 for the dollar fit and USD 3,582.75 for the log fit.

The main cleaning policy and the Section 9 formulas carry forward to regularisation and stability analysis.

**Sources.** [Diagnostic report and plots](../reports/ols_diagnostics.md) · [Diagnostic implementation](../src/diagnostics.py) · [Decision log](../DECISIONS.md)
