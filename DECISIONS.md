# Modelling decision log

Spec section 2.3 requires a record of every modelling decision made after looking at validation results. Add an entry for each one, oldest first. No decision may draw on the final test set, which is evaluated once, after the model is locked.

## Entry format

### YYYY-MM-DD: short title

- **Decision:** what changed (term added or dropped, transformation, cleaning rule, hyperparameter grid, ...)
- **Evidence:** the validation output that prompted it (fold metrics, AIC/BIC, a diagnostic test, a plot)
- **Alternatives considered:** and why they were rejected
- **Seeds and data:** the seeds, folds and sample the evidence came from

## Log

### 2026-12-04: Repeat listings are price-multiplied copies (proposed, not adopted)

- **Decision:** Proposed for the owner to decide. The main analysis keeps every listing, with standard errors clustered by stone (ANALYSIS_PLAN.md section 10). Proposed addition: a sensitivity version that keeps one listing per stone, with its selection rule fixed before any of its results are seen. The rule is open: the cheapest copy (removes the multiplier but selects on price), the dearest copy (the mirror image), or a hash of `row_id` (neutral, but keeps a mix of both). The x > y indicator is not a candidate term: it marks which copy a listing is, not a property of the stone.
- **Evidence:** reports/eda.md section 6 (post hoc, descriptive). Of 3,616 stones listed twice in the model-choice sample, 3,489 have x and y recorded the other way round in the two listings. Their price ratios sit at fixed factors that depend on the price tier: about 1.283 when the cheaper listing is under $900, 1.069 from $900 to $2,300, 1.018 from $2,300 to $10,000, and 1.009 above. The dearer copy is recorded with x > y in 99–100% of pairs in every tier except one: stones under 1 carat priced $2,300–10,000 (34%). Where the two cut grades differ, the dearer copy has the better cut in 1,161 of 1,251 stones. Listing-view estimates move with the treatment of the copies: H1's bend is 0.0008 with every listing and 0.0308 with only the cheapest copy, H3a-cut −0.0304 and −0.0054, and H7's x > y coefficient 0.0451 and −0.0210.
- **Alternatives considered:** Clustered standard errors alone, the current plan, which leaves the fixed multipliers in the fit as structured noise. Dropping every repeat-listed stone, which loses 39% of the rows.
- **Seeds and data:** Model-choice sample, cleaning version main (18,864 rows); no randomness.

### 2026-12-04: Prices end at the data's maximum (proposed, not adopted)

- **Decision:** Proposed for the owner to decide: report cross-validated and test errors by carat band (under 1, 1–1.5, 1.5–2, 2–2.5, 2.5 or more), treat predictions above $18,823 as extrapolation, and examine the listings of 2.5 carats or more in the influence analysis [guide §10.5]. No change to rows or terms.
- **Evidence:** reports/eda.md section 6 and Figure 8 (post hoc, descriptive). Listings of 1.5 carats or more barely thin out up to $18,823 and then stop. The mean R4 residual is −0.041 at 2–2.5 carats and −0.354 at 2.5 carats or more (44 listings). Truncation by the source is the likeliest explanation, but grade composition among large stones or curvature in carat could contribute.
- **Alternatives considered:** A truncated-regression sensitivity version at log(18,823), which relies on normal errors and the chosen carat terms. Restricting estimation to smaller stones, which changes the population and must use carat, never price, or it adds truncation of its own.
- **Seeds and data:** Model-choice sample, cleaning version main (18,864 rows); no randomness.

### 2026-12-07 · Admit the three planned score variants to selection

- **Decision.** Admit cubic log carat, the grouped carat-step indicators, and clarity × color to the Section 9 score-model pool, in their predeclared order. Carry the AIC and BIC formulas forward as candidates for diagnostics and stability checks.
- **Evidence.** The [Section 9 selection report](reports/ols_selection.md) shows that each variant cleared the corrected standard-error rule. On their final comparisons, the mean log RMSE gains were 0.006883, 0.002623, and 0.004001, respectively, and dollar RMSE and MAE improved in each comparison. The score searches retained 19 terms for AIC and 18 for BIC.
- **Alternatives considered.** The original score specification and the one-hot benchmark remain in the validation comparison. The predeclared checks support expanding the score search pool.
- **Seeds and data.** Main model-choice sample (18,864 listings), 50 committed grouped folds and grouped inner folds derived from seed 42.

### 2026-12-07 · Keep the Cook screen as an influence sensitivity

- **Decision.** Carry the Section 9 formulas and main cleaning policy forward. Keep Cook-based exclusion as a sensitivity, and interpret log carat and log volume jointly when discussing coefficient stability.
- **Evidence.** Log carat and log volume correlate at 0.99939. Removing the high-Cook listings from training increased mean validation RMSE for every candidate and raised BIC score OLS RMSE from USD 668.31 to USD 678.89. The dollar-price BIC sensitivity reached USD 796.65 overall. [Section 10 diagnostics](reports/ols_diagnostics.md)
- **Alternatives considered.** The matched comparisons include training-only Cook exclusions and direct dollar-price OLS with the BIC formula. The log-price primary fits had lower overall RMSE.
- **Seeds and data.** Main model-choice sample (18,864 listings) and the 50 committed grouped folds, base seed 42.
