# Analysis plan

Fixed on 3 December 2026 and amended on 4 December 2026 (section 10), both before any check related price to the predictors. Everything examined on the full data is listed here: the data-quality checks in section 2, the audit in [reports/data_audit.md](reports/data_audit.md), which summarises columns one at a time and compares predictors with each other, the correlation between log carat and log volume in section 5, and the split's balance checks in [reports/sample_split.md](reports/sample_split.md), which compare the samples one column at a time. Price enters them only through the positivity check, the duplicate comparisons and its own distribution.

Decisions made after this point go in [DECISIONS.md](DECISIONS.md), as section 9 describes. Amendments made before the exploration are listed in section 10. Section numbers in brackets refer to the project guide.

## 1. Questions and evidence

Prediction and inference are answered separately [§3.1]: prediction by cross-validation and one scoring pass on the test set, inference by robust tests on a sample that played no part in choosing the model.

| Research question [§1.2] | Kind | Evidence |
|---|---|---|
| How accurately does a linear model predict price on unseen diamonds? | Prediction | Repeated and nested CV, then the test-set pass: RMSE and MAE in dollars, R², generalisation gap |
| Levels, logs, polynomials or interactions? | Prediction and diagnostics | CV error of the alternatives, RESET, residual plots |
| What do quality and dimensions add beyond carat? | Both | CV error over the carat-only baseline; block tests in section 7 |
| Does a larger model earn its extra parameters? | Prediction | AIC and BIC on the model-choice sample, CV error, the one-standard-error rule |
| Do Ridge, Lasso or Elastic Net beat OLS? | Prediction and stability | Nested CV on the same folds as OLS; coefficient stability |
| Are signs, selected terms and errors stable? | Stability | Repeated CV, at least 500 bootstrap refits that redo the selection, cleaning sensitivity |
| Which effects are significant, and do they matter? | Inference | Block and coefficient tests on the significance sample, with standard errors clustered by stone and HC3 beside them; effects in percent and dollars (section 8) |

## 2. Data cleaning rules

`src/clean.py` (built in §4) adds a flag column for every rule that needs no learned threshold, plus the `group_id` used in section 3, and writes every row to `data/processed/`. It keeps this section's counts as `PLANNED_COUNTS` and stops before writing anything if a fresh count differs (a deliberate rule change updates both), and writes the audit to `reports/data_audit.md` [§4.4]. Exclusions happen only when a modelling sample is built from those flags, through the cleaning versions in `CLEANING_VERSIONS`, so nothing is silently dropped [§4.3].

No exclusion rule uses price. Price is checked only for being positive and, in the exact-duplicate flag, compared between rows. The two consistency rules apply only to rows whose x, y and z are all positive. Counts are for the raw file.

| Flag | Rule | Rows | Main analysis |
|---|---|---|---|
| `nonpositive_price` | price ≤ 0 | 0 | Excluded: not a valid target |
| `zero_dimension` | x, y or z is 0 or less | 20 | Excluded: physically impossible, and log(x·y·z) is undefined |
| `inconsistent_dimensions` | depth differs from 200·z/(x+y) by more than 10 points, or x/y is outside 0.5–2, or y/z is outside 1–3 | 19 | Excluded: the measurements contradict each other |
| `depth_mismatch` | depth differs from 200·z/(x+y) by more than 1 point, up to 10 | 61 | Kept and flagged: more than rounding, but possibly a genuine measurement difference |
| `exact_duplicate` | identical to another row in all ten columns, with x and y in either order | 289 rows in 143 groups | Kept and flagged |
| `near_duplicate` | the same stone listed again: identical to another row in carat, color, clarity, depth, table, x, y and z, with x and y in either order, while price and cut may differ; includes every exact duplicate | 20,940 rows in 10,419 groups | Kept and flagged; each group stays together in every split (section 3) |

Sample flow for the main analysis: 53,940 raw rows, 39 excluded, 53,901 modelling rows. One exact-duplicate pair has zero dimensions, so the modelling rows hold 287 exact duplicates in 142 groups and 20,938 near-duplicates in 10,418 groups. No row has a missing value, and every category label is valid.

**Extreme values** are flagged after the split, because their thresholds must come from training data [§4.3, §6.4]. Robust z-score and IQR cut-offs are learned on the model-choice sample, or inside each training fold during cross-validation, and applied unchanged to the other rows. The screened columns are carat, depth, table, the smaller and larger of x and y, z, the length-to-width ratio max(x, y)/min(x, y), the mean diameter over z, (x + y)/(2z), and carat ÷ (0.0061·x·y·z), the recorded weight relative to the standard estimate for a round brilliant, which checks carat against the dimensions [§7.2]. None depends on which diameter was recorded as x, so every listing of a stone gets the same flags (section 10). A value is flagged when its modified z-score, 0.6745·(value − median)/MAD, is beyond ±3.5, or when it lies more than 3 × IQR beyond the quartiles. Price is not screened: an unusual price is judged against the predictors, through residuals and Cook's distance. Flagged rows are kept and examined in the influence analysis [§10.5].

Sensitivity analyses [§12.6], each compared with the main analysis:

- keep the 19 inconsistent rows, excluding only the 20 impossible ones (version `impossible_only`, 53,920 rows);
- drop the extra copies of exact duplicates, keeping the lowest row number in each group (version `no_duplicate_copies`, 53,756 rows);
- winsorise numeric tails at cut-offs learned from training data;
- exclude rows with high Cook's distance, as a sensitivity check only;
- price in dollars instead of log price, and one-hot grades instead of scores.

## 3. Samples

Every raw row is assigned to one sample once, with seeds from `src/config.py`, right after the §4 cleaning step and before any exploration. Fixing the assignment on raw rows keeps it the same under every cleaning policy above.

| Sample | Share | Use |
|---|---|---|
| Model choice | 35% | All exploration, feature decisions, AIC and BIC, nested CV tuning and stability analyses |
| Significance | 35% | One fit of the locked model, for the tests in section 7. Never used to choose anything |
| Test | 30% | One scoring pass after everything is locked (below) |

- Each sample is stratified on ten price bands, deciles of the rows ordered by each group's mean log price, which are used for splitting only and never enter a model [§6.2].
- The near duplicates of section 2, repeat listings of one stone, form one group each (`group_id`, the lowest row number in the group): 10,419 groups covering 20,940 rows, all 289 exact duplicates among them. Each group goes to a single sample and, inside the model-choice sample, to a single cross-validation fold, so no repeat listing recorded with the same measurements, color and clarity appears on both sides of any split [§6.3]. Listings whose recorded measurements differ slightly, at most a few hundred pairs, are not caught.
- **Cross-validation folds.** Five folds in each of ten repeats inside the model-choice sample are fixed with the split, so every cross-validated comparison uses the same folds [§6.3, §11]. Nested-CV inner folds come from the same allocator applied to each outer training set.
- The assignment and the folds are in `data/splits/`, committed and hash-locked; `src/split.py` draws them as section 10 describes, and [reports/sample_split.md](reports/sample_split.md) gives the checks and the balance between samples.
- **Test-set pass.** Once the specification and every tuning choice are locked, each of the six models in the guide's final comparison matrix (full OLS, AIC-selected OLS, BIC-selected OLS, Ridge, Lasso and Elastic Net) is refitted on the model-choice and significance samples together and scored once on the test set. All six scores are reported, and none of them can change the choice of model [§1.5, §14.3].

## 4. Target

- Inference uses log(price), so effects read as percentage price changes.
- Prediction reports errors in dollars. Log-price predictions are converted back with Duan's smearing factor, estimated on training residuals. A model of price in dollars is fitted as a benchmark [§7.1].
- AIC and BIC are compared only between models with the same target and the same rows [§9.2].

## 5. Candidate terms

The 18 terms follow the guide's candidate specification [§3.3], with term 4 amended in section 10. Their exact definitions and order are in `src/terms.py`, the single source for every later step, and `src/features.py` builds their columns. `venv/bin/python -m src.terms` prints them and checks them against the locked list, whose SHA-256 fingerprint is `654ab205e2a30ee00112b8fb9b4581bda7dfd89129a926332e1a0dd5884ac5bf`.

| # | Term | Guide name | Definition | Block |
|---|---|---|---|---|
| 1 | `log_carat_c` | log_carat | log(carat) − training mean | carat |
| 2 | `log_carat_c_sq` | log_carat_sq | `log_carat_c`² | carat |
| 3 | `log_volume` | log_volume | log(x·y·z) | volume |
| 4 | `lw_ratio` | aspect_xy | max(x, y) / min(x, y), the length-to-width ratio | shape |
| 5 | `depth_c` | depth_c | depth − training mean | depth |
| 6 | `depth_c_sq` | depth_c_sq | `depth_c`² | depth |
| 7 | `table_c` | table_c | table − training mean | table |
| 8 | `table_c_sq` | table_c_sq | `table_c`² | table |
| 9 | `cut_c` | cut_score | cut score (Fair = 1 … Ideal = 5) − training mean | cut |
| 10 | `cut_c_sq` | cut_score_sq | `cut_c`² | cut |
| 11 | `color_c` | color_score | color score (J = 1 … D = 7) − training mean | color |
| 12 | `color_c_sq` | color_score_sq | `color_c`² | color |
| 13 | `clarity_c` | clarity_score | clarity score (I1 = 1 … IF = 8) − training mean | clarity |
| 14 | `clarity_c_sq` | clarity_score_sq | `clarity_c`² | clarity |
| 15 | `carat_x_cut` | carat_x_cut | `log_carat_c` × `cut_c` | carat × quality |
| 16 | `carat_x_color` | carat_x_color | `log_carat_c` × `color_c` | carat × quality |
| 17 | `carat_x_clarity` | carat_x_clarity | `log_carat_c` × `clarity_c` | carat × quality |
| 18 | `table_x_cut` | table_x_cut | `table_c` × `cut_c` | table × cut |

- **Centring.** The guide's table already centres depth and table. Log carat and the three scores are centred too, before they are squared or multiplied. OLS predictions are unchanged, the main effects stop sharing variance with their squares and interactions, and each main effect becomes the effect for an average diamond [§7.4]. Every centring mean is learned from the training data of the fit that uses it.
- **Collinearity.** Log carat and log volume measure nearly the same thing (correlation 0.999 in the modelling rows), so their individual coefficients will be unstable whatever the centring. The VIF and condition-number checks [§10.4] and the regularised models deal with this; it is expected, not a reason to change the list.
- **Hierarchy.** A square or an interaction stays in a model only with its main effects [§7.4, §9.2]; `missing_parents()` checks this. A square or interaction can be dropped on its own. Blocks group terms for the tests in section 7 and are not selection units.
- **Undefined values.** After the cleaning rules, x, y and z are all positive, so every term is defined.
- **Term counts** [§3.2]: the score model has 18 terms and 19 estimated coefficients with the intercept; the one-hot benchmark has 15 terms and 47 coefficients.

## 6. One-hot benchmark

The scores assume equally spaced grades, so they are tested against a one-hot version [§3.3, §7.3]. It keeps the eight size and proportion terms, replaces each score and its square with dummy columns against the worst grade (Fair, J and I1), and forms the four interactions with every dummy column. Each grade's dummy group, and each interaction's columns, enter or leave a model together [§9.2]; `benchmark_missing_parents()` applies the hierarchy rule to these groups. The two versions are compared by CV error, and by AIC and BIC on the same rows.

## 7. Significance tests

The locked model is fitted once, by unpenalised OLS, on the significance sample. Its standard errors are cluster-robust, with clusters by `group_id`, because a stone's repeat listings share unexplained price; HC3 standard errors are reported beside them [§10.2, §13.6] (section 10). The test families are fixed when the model is locked, before that fit.

| Test | Family and correction |
|---|---|
| All slopes zero (cluster-robust Wald test) | Reported alone |
| One joint Wald test per block of `src/terms.py` present in the locked model: carat, volume, shape, depth, table, cut, color, clarity, carat × quality, table × cut | Holm across these block tests, α = 0.05 |
| Each coefficient: estimate, cluster-robust standard error, t, p and 95% interval, with the HC3 standard error beside them | Raw p-values, plus Holm-adjusted across all slopes of the locked model |
| Any test devised after the significance sample has been fitted | Benjamini-Hochberg within its own family, labelled exploratory [§13.4] |

- No p-values come from Ridge, Lasso or Elastic Net fits [§13.5].
- Bootstrap intervals that repeat the whole selection are reported beside the robust intervals as a sensitivity check [§13.7].

## 8. Practical effects

Each effect is one realistic change to a reference diamond, such as one grade step up from its grade, or a move across a measurement's interquartile range [§13.2]. With c = x_after − x_before, the row of design-column changes, the change in predicted log price is Δη = cᵀβ. Every column the change touches moves together, so squares and interactions are included. The interval for Δη uses cᵀVc, with V the cluster-robust covariance; the HC3 interval is reported beside it.

- **Percent:** exp(Δη) − 1, with the interval ends transformed the same way.
- **Dollars:** the difference between the two predicted prices, each exp(η) times Duan's smearing factor.
- **Reference diamond:** the real stone in the model-choice sample closest to the medians of carat, depth, table and the three grade scores, in standardised distance, with its own x, y and z. Ties go to the lowest row number.
- **Moving carat:** x, y and z scale by the cube root of the carat ratio, so log volume moves with log carat and the stone's shape is unchanged. A change in depth or table changes only that column.

A significant effect that moves price by a trivial amount is described as such [§13.8].

## 9. Changes after this point

The model-choice sample exists for exploring and choosing. Changes based on it (new transformations, terms dropped or added, revised cleaning rules) are expected. Each gets a dated entry in DECISIONS.md: what changed, the evidence, the alternatives considered, and the seeds and sample behind the evidence. A term or transformation other than the three variants named in section 10 is added only by passing their adoption rule on the frozen folds, after them, and is labelled post hoc in DECISIONS.md and the model card, because the rows that suggested it also judge it. Selection in guide section 9 may still drop terms. Because the significance sample stays untouched until the model is locked, these changes leave the section 7 tests confirmatory [§13.6].

A change made after the significance sample or the test set has been used makes every affected test exploratory, and the change is reported as such. The test set is scored in one pass only, as section 3 describes.

## 10. Amendments before the exploration

### 3 December 2026

Made while building and reviewing the §4 cleaning step, before the samples were drawn. None changes an exclusion, the target, a candidate term or a test.

- **Extreme-value screen.** Its columns and thresholds (section 2) were specified, and so was the copy that `no_duplicate_copies` keeps: the lowest row number in each group.
- **Near duplicates are repeat listings of one stone.** The review found that x and y, two girdle diameters, are recorded in no fixed order, and that many stones are listed twice with the two swapped, often under a neighbouring cut grade. Matching the nine non-price columns as stored had found 685 rows in 340 groups. Taking x and y in either order adds 12,893 rows, and letting the cut grade differ adds 7,362 more, giving 20,940 rows in 10,419 groups. These listings now stay together in every split. Exact duplicates do not change.
- **Carat against the dimensions.** The review found six rows, in three pairs, whose carat is about half what x, y and z imply (36652/36653, 41020/41021 and 43425/43426), which no exclusion rule caught. Carat ÷ (0.0061·x·y·z) joins the extreme-value screen, so they will be flagged for the influence analysis.

### 4 December 2026

Made before any check related price to the predictors. The decisions on term 4, the standard errors and the half-carat rows were taken before the samples were drawn, the sampling method was fixed with the draw, and the rest was written just after it, following an independent review. They change term 4, the extreme-value screen's columns and the covariance behind sections 7 and 8, fix how the samples and folds are drawn, and fix the exploration's rules. No exclusion, target or test family changes.

- **Term 4 is the length-to-width ratio.** x and y are recorded in no fixed order, so x/y would depend on which diameter a seller wrote first. Term 4 becomes max(x, y)/min(x, y), named `lw_ratio`; its guide name stays aspect_xy, and the fingerprint in section 5 changes with it.
- **The extreme-value screen no longer depends on the order of x and y.** Its x/y and y/z columns, and in principle its separate x and y columns, could flag a stone in one listing and not in another. The smaller and larger of x and y, `lw_ratio` and the mean diameter over z, (x + y)/(2z), take their place (section 2), so every listing of a stone gets the same flags. The thresholds and the exclusions do not change.
- **Standard errors are clustered by stone.** Repeat listings share carat, color, clarity and the dimensions, so their unexplained prices are likely correlated, and HC3 alone would understate the uncertainty. Sections 7 and 8 use cluster-robust standard errors with clusters by `group_id` (statsmodels `cov_type="cluster"`, default small-sample correction) and report HC3 beside them. The exploration's H8 shows how much this matters but does not change it.
- **The six half-carat rows stay in.** They are kept in the main analysis; the extreme-value screen flags them through carat ÷ (0.0061·x·y·z), and the influence analysis examines them [§10.5]. 41020 and 41021 differ in recorded depth (59.0 against 58.8), so they are separate groups, one of the uncaught repeat listings that section 3 describes: the draw put 41020 in the test sample and 41021 in the model-choice sample. 36652/36653 and 43425/43426 are in the significance sample, so only 41021 can be examined before the model is locked.
- **How the samples are drawn.** The units are the stones: every `group_id`, 43,419 in all (the 10,419 near-duplicate groups and 33,000 rows listed once). Groups are ordered by their mean log price, ties by `group_id`, and cut into ten bands of about equal rows: with the rows numbered 0 to N − 1 in that order, a group starting at row s with n rows joins band ⌊10(2s + n)/(2N)⌋, the band holding the midpoint of its rows (for an even n, its upper middle row). Within a band, groups are ordered by SHA-256 of `samples|42|<group_id>` and cut at the group boundaries nearest 35% and 70% of the band's rows, the lower boundary on a tie, so every sample is within five rows of its share in every band. The folds use the same bands, the salts `folds|42|<repeat>|<group_id>` for repeats 0–9 and cuts at 20%, 40%, 60% and 80%. Nested CV will use five inner folds in each outer training set, cut the same way with the salts `inner|42|<repeat>|<outer fold>|<group_id>`. The balance between samples is checked column by column [§6.2]: a standardised mean difference above 0.06 starts a search for a bug, and the seed is never changed to improve balance.
- **The exploration's rules are fixed.** [reports/eda_hypotheses.md](reports/eda_hypotheses.md) sets eight hypotheses with their statistics and verdict rules before `src/eda.py` runs. It names three variants that guide section 9 compares with the score model whatever the plots show: a cubic in log carat, price steps at 0.5, 1, 1.5 and 2 carats, and clarity × color (`VARIANT_TERMS` in `src/terms.py`, fingerprint `ce13d1383d69159eab27d0d912a15aaf8bdedab7370359b15fb581fd9281bbfc`). It also fixes the rule for adopting one: a cross-validated gain in log-price RMSE above one corrected standard error on the frozen folds, with dollar errors worse by no more than one corrected standard error. A term suggested only by looking at the model-choice rows, in the exploration's figures or the diagnostics of guide section 10, can enter the model only by passing the same rule after the three variants, and stays labelled post hoc (section 9).
