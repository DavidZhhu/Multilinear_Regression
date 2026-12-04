# Exploration rules (Section 5)

Fixed on 4 December 2026 and committed with the sample split, before `src/eda.py` existed in the repository or had run. For each hypothesis they set the statistic, the rows, the thresholds and the verdict rule, so the plots cannot choose them. `src/eda.py` applies them unchanged and writes the results to `reports/eda.md`, with its figures in `reports/figures/eda/`; this file is not edited afterwards. Any change made after the first run is reported there as a deviation, with its reason, and the verdicts it affects are labelled post hoc.

The verdicts are exploratory. The same rows serve model choice in guide sections 8–12, so nothing here is a test, and no p-value is computed.

## 1. Rows, weights and intervals

- **Rows.** The model-choice sample under the main cleaning version, `load_model_choice("main")` in `src/data.py`: 18,864 listings of 15,185 stones (`group_id`s: 3,641 near-duplicate groups listed two to five times, in 7,320 rows, and 11,544 stones listed once). Flagged and excluded rows are inspected with `load_model_choice(None)`, which also returns model-choice rows only. Significance and test rows are never returned or used.
- **Two views.** In the listing view every listing weighs 1: these are the rows the models will be fitted on. In the stone view each listing weighs 1/m, where m is the number of its stone's listings among these rows, so every stone counts once; a stone listed under two cut grades is split between them.
- **Centring.** Centred columns subtract the mean of all these rows in the listing view. Every fit in sections 1–5 uses these constants, in both views and in every draw, the quintile fits and the fits without flagged rows included; section 6's adoption rule instead learns the centring in each training fold, as plan section 5 requires. The verdict statistics of H1, H3b, H4-depth, H5, H6, H7 and H8 do not depend on the constants. H3a's does, because each quintile's linear score coefficient is the slope at these constants, and so does H4-table's, the table curve of a stone at the cut-score constant (R4 holds table × cut). So do H2's VIF of `log_carat_c`, the VIFs of the 18 terms shown in section 5 and H8's standard-error ratios.
- **Bootstrap.** 500 resamples of stones, with replacement. Stones are taken in ascending `group_id` order, and draw b = 0, 1, …, 499 is `rng.integers(0, G, size=G)` from a single `numpy.random.default_rng(42)`, where G is the number of stones. A listing's frequency in a draw is the number of times its stone was drawn. The same 500 draws serve every statistic and both views, and every draw is kept.
- **Intervals.** The 2.5th and 97.5th percentiles of a statistic's 500 bootstrap values (NumPy's default linear method). They describe sampling spread; they are not tests.
- **Fixed points.** Computed once from all these rows in the listing view, with NumPy's default percentiles, and not recomputed in the draws:
  - the 1st and 99th percentiles of carat (H1);
  - the 20th, 40th, 60th and 80th percentiles of carat. Quintile 1 is carat ≤ P20, quintile k = 2, 3, 4 is P(20k − 20) < carat ≤ P(20k), and quintile 5 is carat > P80. H3 uses quintiles 1 and 5;
  - the 5th and 95th percentiles of depth and of table (H4);
  - the 25th and 75th percentiles of table (H6);
  - the 1st and 99th percentiles of `lw_ratio` (H7).

  Each range is covered by a grid of 201 evenly spaced points (H1's in log carat).

## 2. Reference fits

Weighted least squares, with weights equal to the view's weight times the draw's frequency; in the listing view of all the rows this is ordinary least squares. Fits are solved as minimum-norm least squares (`numpy.linalg.lstsq`), so a column with zero total weight in a draw gets a zero coefficient and changes nothing else. Only coefficients, fitted values and residuals are used. The one exception is H8, which also computes standard errors, for their ratio. No p-values, AIC, BIC or term selection.

| Fit | Target | Columns besides the intercept |
|---|---|---|
| R0 | log price | centred log carat |
| R1 | log price | R0, and its square |
| R2 | log price | R1, the centred cut, color and clarity scores (Appendix A: worst grade 1) and their squares, as in terms 9–14 |
| R3 | log price | R1, and one-hot grades: a 0/1 column per grade above Fair, J and I1 |
| R4 | log price | R3, centred depth, its square, centred table, its square, and the product of centred table and the centred cut score (table × cut) |
| R5 | log price | R2, and R4's depth and table columns, table × cut included |
| L | price in dollars | carat, and the three scores |

R4 adjusts for the grades with one-hot columns, the most flexible form, so that curvature in a grade's premium cannot leak into the depth, table, shape or residual statistics built on it, and it holds table × cut, so that an interaction between them cannot pass for a table optimum. R5 is its counterpart with scores, for the score slopes of H3a.

## 3. Verdict rule

δ = 0.03 log points, about 3% of price: the smallest effect worth acting on. Each statistic below states the contrast it measures. H3 uses one grade step and H6 the interquartile range of table, the contrasts plan section 8 uses; H1 (a doubling of carat), H4 (the P5–P95 range) and H7 (the P1–P99 range of `lw_ratio`) use the contrasts they state, for the reasons given there, and no verdict is recomputed on another contrast.

Each statistic S has a region the hypothesis predicts and a region it rules out. A part is:

- **consistent** if its 95% interval lies entirely inside the predicted region;
- **not consistent** if its interval lies entirely inside the ruled-out region;
- **inconclusive** otherwise.

"|S| ≥ δ" predicts S ≥ δ or S ≤ −δ and rules out −δ < S < δ; its interval must lie entirely on one side to be consistent. A hypothesis with several parts is consistent when every part is, not consistent when any part is, and inconclusive otherwise; H3 and H4 instead give each part its own verdict. Parts are combined within each view first. Every verdict is worked out in both views, and where the two views disagree the verdict is **inconclusive (depends on weighting)**. H8 has only the listing view.

## 4. Hypotheses

**H1. Price rises faster than carat, and the log–log curve bends** (terms 1–2).

- S1 = the slope of log carat in R0. Predicted: S1 ≥ 1 + δ/ln 2 = 1.0433, that is, price per carat rises by at least δ for every doubling of carat. Ruled out: S1 < 1.0433.
- S2 = the largest absolute gap between the fitted log prices of R1 and R0 over the log-carat grid from P1 to P99: how far the curve departs from a straight line within the bulk of the carat range. Predicted: S2 ≥ δ. Ruled out: S2 < δ.

**H2. The size measures nearly duplicate each other** (terms 1 and 3).

- S = the smaller of the variance inflation factors (VIFs) of `log_carat_c` and `log_volume` among the 18 columns of the score model built by `src/features.py`. A VIF is the matching diagonal element of the inverse of the columns' correlation matrix (weighted in the stone view). Predicted: S ≥ 10. Ruled out: S < 10.

**H3. Grade premiums change with size (H3a), and grade steps are unevenly spaced (H3b).** One verdict for each quality q = cut, color, clarity and each part: six in all.

- H3a-q (terms 15–17): in carat quintiles 1 and 5 separately, fit log price on R5's columns. S = q's linear score coefficient in quintile 5 minus that in quintile 1. With the squares in the fit and the section 1 constants, this is the price of one grade step at the listing-view mean grades of all these rows, the same point in both quintiles, so S is how much more one grade step is worth for the largest stones than for the smallest. Predicted: |S| ≥ δ. Ruled out: |S| < δ.
- H3b-q (the scores against the one-hot benchmark, terms 9–14): from R3, q's grade effects β_s for scores s = 1, …, K, with β_1 = 0 for the worst grade and K the number of grades. An unweighted least-squares line is fitted through the K points (s, β_s), and d_s = β_s − line(s). The grade g* with the largest |d_s| in the fit to all the rows is fixed for that view, and S = d_g*, recomputed at g* in every draw: the largest gap between a grade's own effect and an evenly spaced scale. Predicted: |S| ≥ δ. Ruled out: |S| < δ.

**H4. Depth and table each have a price peak inside their central range** (terms 5–8). One verdict for each.

- For v = depth or table, f(v) = b₁(v − v̄) + b₂(v − v̄)², with R4's coefficients for v's centred column and its square and v̄ the section 1 constant; for table this is the curve of a stone at the cut-score constant. S = the largest f over the grid from P5 to P95 minus the larger of f(P5) and f(P95): how much a stone at the best value inside the central range beats one at its better end. Predicted: S ≥ δ. Ruled out: S < δ.
- Reported beside it, outside the verdict: the same statistic without the rows that the extreme-value screen flags, with cut-offs learned on these rows (`fit_extreme_cutoffs()` in `src/clean.py`). All listings of a stone get the same flags, so whole stones drop out and m is unchanged for the rest.

**H5. In dollars the residual spread grows with price; in logs it is roughly even** (the log target, guide section 7.1).

- Rows are ordered by fitted value, ties by `row_id` (a stable sort), and cut into ten deciles of equal total weight; a row joins the decile that holds the middle of its weight. The spread of a decile is the weighted standard deviation of its residuals about their weighted mean, dividing by the decile's total weight.
- S_a = the spread of the top decile over the spread of the bottom decile, from L. Predicted: S_a ≥ 3. Ruled out: S_a < 3.
- S_b = the same ratio from R2. Predicted: 2/3 ≤ S_b ≤ 3/2. Ruled out: S_b < 2/3 or S_b > 3/2, with the interval entirely on one side.

**H6. The table effect depends on cut** (term 18).

- With β the coefficient of table × cut in R4, S = β × (P75 − P25 of table): how much more the log price changes across the table's interquartile range for a stone one cut grade higher. Predicted: |S| ≥ δ. Ruled out: |S| < δ.

**H7. Out-of-roundness is associated with residual price; which of x and y is larger is not** (term 4).

- Fit R4 plus `lw_ratio` = max(x, y)/min(x, y), winsorised at its P1 and P99, and one 0/1 column for x > y (x ≤ y is the reference).
- S_a = the `lw_ratio` coefficient × (P99 − P1 of `lw_ratio`): the change in log price from the roundest to the least round stones in the bulk of the data. Most stones are close to round, so out-of-roundness is a matter of the upper tail, and this range is the contrast term 4 has to capture; winsorising keeps a few far-out-of-round listings from setting the slope. Predicted: |S_a| ≥ δ. Ruled out: |S_a| < δ.
- S_b = the coefficient of x > y: the price difference between the two ways of recording the same diameters. Predicted: |S_b| < δ. Ruled out: |S_b| ≥ δ, with the interval entirely on one side.
- Reported beside it, outside the verdict: S_a from the same fit with `lw_ratio` not winsorised.

**H8. A stone's listings share unexplained price** (the covariance estimator, plan section 7).

- Listing view only. Take R4's residuals and every ordered pair of two different listings of the same stone, from stones with at least two listings among these rows. S = the Pearson correlation over these pairs, each weighted by its stone's frequency in the draw. Predicted: S ≥ 0.2. Ruled out: S < 0.05. An interval between the two is inconclusive.
- Reported beside it, outside the verdict: for every R4 coefficient, the ratio of its cluster-robust standard error (clusters by `group_id`; statsmodels `cov_type="cluster"` with its default small-sample correction) to its HC3 standard error.
- H8 informs the covariance choice but does not make it: plan section 10 already fixes cluster-robust standard errors by stone as the primary ones, with HC3 beside them.

## 5. What is shown besides the hypotheses

Descriptive only, with no verdict. Listings and stones are both counted, and a cell with fewer than 30 stones is marked too sparse to read. Smoothed curves are LOWESS with a span of 10% of the rows, no robustness iterations and interpolation over 0.5% of the x range, and are labelled as a visual aid.

- **Guide 5.1:** histograms of price and log price with skewness, kurtosis and upper quantiles; carat on both scales, with its most common values and the counts of stones of 2 and 3 carats or more; the nine screened columns of `src/clean.py` (carat, depth, table, the smaller and larger of x and y, z, `lw_ratio`, (x + y)/(2z) and carat ÷ (0.0061·x·y·z)) with their central ranges and the extreme-value cut-offs learned on these rows, and x, y, x/y and y/z as recorded; grade counts from worst to best, overall and by carat quintile; the flagged rows of the model-choice sample, including which of the 39 excluded rows and the six half-carat rows fall in it.
- **Guide 5.2:** price against carat in dollars and in logs, with a smoothed curve; price per carat against carat; log price by grade, overall and within carat quintiles; log price against log volume, depth and table, and binned mean log price against each of them by cut grade; correlations before and after taking logs.
- **Guide 5.3:** residuals of R0 and R1 against log carat, and the mean R1 residual in 0.01-carat bins from 0.30 to 2.20 carats around the round weights 0.5, 1, 1.5 and 2; VIFs of the 18 terms, and among carat, x, y, z and x·y·z as the guide asks; the H3 grade effects; depth and table components with partial residuals, computed by hand from R4; residuals against fitted values for L and R2, residual spread by fitted decile, and Duan's smearing factor by carat quintile from R4's residuals; R4 residuals against `lw_ratio` and by which diameter is larger; price differences among listings of the same stone.

## 6. Variants named now

These are compared with the score model in guide section 9 whatever the exploration shows. Their exact definitions are `VARIANT_TERMS` in `src/terms.py`, whose SHA-256 fingerprint is `ce13d1383d69159eab27d0d912a15aaf8bdedab7370359b15fb581fd9281bbfc`, and their columns come from `build_variants()` in `src/features.py`.

| Variant | Column(s) | Terms added | Coefficients added |
|---|---|---:|---:|
| V1 `log_carat_c_cu` | `log_carat_c`³ | 1 | 1 |
| V2 `carat_steps` | 1[carat ≥ t] for t = 0.5, 1.0, 1.5, 2.0 | 1 | 4 |
| V3 `clarity_x_color` | `clarity_c` × `color_c` | 1 | 1 |

With all three the score model would have 21 terms and 25 coefficients, intercept included.

**Adoption rule.** On each of the 50 fold-repeats in `data/splits/cv_folds.csv` (main-version rows), fit the score model with and without the variant on the training folds, centring included, and score the held-out fold.

- Gain: the mean over the 50 of the log-price RMSE without the variant minus with it. Its standard error is corrected for overlapping training sets (Nadeau and Bengio): √((1/50 + 1/4) · s²), where s² is the sample variance (divisor 49) of the 50 paired differences.
- The variant is adopted if the gain exceeds one corrected standard error and, for dollar RMSE and dollar MAE (Duan's smearing factor fitted in each training fold), the mean paired increase is no more than its own corrected standard error.
- If several pass, they are added one at a time in the order V1, V2, V3, each checked again against the model holding the variants adopted so far.
- A term or transformation suggested only by looking at these rows, in the exploration's figures or the diagnostics of guide section 10, is recorded in DECISIONS.md. It can enter the model only by passing the same rule after the three variants, and it stays labelled post hoc there and in the model card, because the rows that suggested it also judge it (plan section 9).

## 7. What the exploration may not do

- Compute p-values, AIC or BIC, select terms, or adopt a change.
- Change `src/terms.py`, the cleaning rules or plan sections 1–9.
- Use, return or show a row of the significance or test sample.
