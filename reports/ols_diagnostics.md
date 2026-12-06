# Section 10 · OLS assumptions and regression diagnostics

The seven Section 9 specifications use 18,864 main-policy model-choice listings. Diagnostic tests and influence flags are exploratory. The paired validation checks hold the formula and validation listings fixed and refit within the 50 committed training folds.

Run `venv/bin/python -m src.diagnostics` to reproduce this report, figures and the CSV tables in `outputs/diagnostics/`.

## Specification, variance and residual tails

RESET uses squared and cubed fitted values and stone-clustered covariance. The Koenker Breusch–Pagan and Jarque–Bera statistics use their usual reference distributions. Treat their p-values as diagnostic given the repeated listings. See the residual shapes and validation errors alongside the tests.

| Model | RESET F | p | BP LM | p | JB | p | Skew | Kurtosis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full score OLS | 763.91 | <1e-300 | 1419.54 | 9.1e-291 | 4,366.1 | <1e-300 | -0.10 | 5.35 |
| Full one-hot OLS | 778.33 | <1e-300 | 1142.75 | 3e-209 | 1,732.7 | <1e-300 | 0.13 | 4.46 |
| Variant-augmented score OLS | 130.21 | 8.5e-57 | 1833.34 | <1e-300 | 3,368.0 | <1e-300 | 0.01 | 5.07 |
| AIC score OLS | 127.93 | 8e-56 | 1848.47 | <1e-300 | 3,399.7 | <1e-300 | 0.01 | 5.08 |
| BIC score OLS | 130.10 | 9.5e-57 | 1859.55 | <1e-300 | 3,505.9 | <1e-300 | 0.02 | 5.11 |
| AIC one-hot OLS | 778.33 | <1e-300 | 1142.75 | 3e-209 | 1,732.7 | <1e-300 | 0.13 | 4.46 |
| BIC one-hot OLS | 809.77 | <1e-300 | 1049.63 | 1.3e-192 | 1,775.1 | <1e-300 | 0.13 | 4.48 |

![Residual, spread, Q–Q, influence and partial-residual plots for BIC score OLS.](figures/diagnostics/bic_score_ols.png)

Orange curves show means over fitted-value or predictor bins. In the leverage plot, labels identify the three stones with the largest listing-level Cook distances. Partial residuals include all retained terms that directly use the displayed predictor.

The residual plots show changes in spread and heavy tails. The RESET statistic is much smaller for the variant-augmented score model than for the original score model, and the augmented model still shows evidence of remaining specification error.

- [Full score OLS](figures/diagnostics/full_score_ols.png)
- [Full one-hot OLS](figures/diagnostics/full_one-hot_ols.png)
- [Variant-augmented score OLS](figures/diagnostics/variant-augmented_score_ols.png)
- [AIC score OLS](figures/diagnostics/aic_score_ols.png)
- [AIC one-hot OLS](figures/diagnostics/aic_one-hot_ols.png)
- [BIC one-hot OLS](figures/diagnostics/bic_one-hot_ols.png)

## Multicollinearity

Log carat and log volume have correlation **0.99939**. The raw condition number includes the intercept. The scaled condition number centres and standardises each predictor to unit population standard deviation and retains the intercept. The working table lists the VIF of every predictor.

| Model | Log carat VIF | Log volume VIF | Largest VIF | Term | Raw condition number | Scaled condition number |
|---|---:|---:|---:|---:|---:|---:|
| Full score OLS | 1,373.1 | 1,362.8 | 1,373.1 | log_carat_c | 4,539.5 | 91.4 |
| Full one-hot OLS | 1,512.0 | 1,378.4 | 1,512.0 | log_carat_c | 4,346.0 | 125.2 |
| Variant-augmented score OLS | 1,392.6 | 1,366.8 | 1,392.6 | log_carat_c | 4,548.3 | 121.9 |
| AIC score OLS | 1,383.7 | 1,358.3 | 1,383.7 | log_carat_c | 2,876.5 | 121.4 |
| BIC score OLS | 1,168.7 | 1,148.4 | 1,168.7 | log_carat_c | 2,723.9 | 111.0 |
| AIC one-hot OLS | 1,512.0 | 1,378.4 | 1,512.0 | log_carat_c | 4,346.0 | 125.2 |
| BIC one-hot OLS | 1,155.5 | 1,014.1 | 1,155.5 | log_carat_c | 1,331.4 | 107.8 |

## Influential listings

Flag thresholds are |externally studentised residual| > 3, leverage > 2p/n, Cook’s D > 4/n, |DFFITS| > 2√(p/n), and maximum |DFBETAS| > 2/√n, with p including the intercept. The thresholds mark listings for review. The primary fits retain the main-policy sample.

| Model | Studentised | Leverage | Cook | DFFITS | DFBETAS | Mean log residual at ≥2.5 ct |
|---|---:|---:|---:|---:|---:|---:|
| Full score OLS | 105 | 1,160 | 865 | 865 | 4,570 | -0.377 |
| Full one-hot OLS | 91 | 1,271 | 1,029 | 1,029 | 4,743 | -0.271 |
| Variant-augmented score OLS | 125 | 1,079 | 872 | 872 | 5,672 | -0.010 |
| AIC score OLS | 126 | 1,075 | 885 | 885 | 5,570 | -0.010 |
| BIC score OLS | 124 | 1,119 | 880 | 880 | 5,414 | -0.010 |
| AIC one-hot OLS | 91 | 1,271 | 1,029 | 1,029 | 4,743 | -0.271 |
| BIC one-hot OLS | 88 | 1,308 | 1,086 | 1,086 | 4,661 | -0.272 |

The model-choice sample contains 44 listings at 2.5 carats and above. Below are the largest Cook distances for BIC score OLS and the known carat-to-volume mismatch at row 41021. The full flagged table carries the stone ID, measurements, audit flags, and influence statistics for every flagged entry.

| Row ID | Stone ID | Carat | USD | Carat ÷ estimated carat | Cook’s D | Log residual |
|---|---:|---:|---:|---:|---:|---:|
| 15236 | 15236 | 1.12 | 6,115 | 1.818 | 1.21358 | +0.487 |
| 52861 | 52861 | 0.5 | 2,579 | 0.743 | 0.80539 | +0.825 |
| 52862 | 52861 | 0.5 | 2,579 | 0.743 | 0.80539 | +0.825 |
| 41021 | 41021 | 0.25 | 1,186 | 0.467 | 0.29539 | +0.885 |
| 27416 | 27416 | 5.01 | 18,018 | 1.039 | 0.26056 | +0.651 |

## Matched validation sensitivity

The Cook screen uses each training fit’s Cook distance. The refit re-estimates feature centring and smearing on the retained training rows and predicts the same validation rows. The dollar-price sensitivity uses the BIC score formula directly in dollars. The large-diamond RMSE pools validation predictions, while overall RMSE averages fold scores.

| Model | Sensitivity | Mean train exclusions | Primary RMSE | Sensitivity RMSE | RMSE change | MAE change | RMSE folds improved | Primary large RMSE | Sensitivity large RMSE | Nonpositive predictions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full score OLS | Cook sensitivity | 703.3 | 906.56 | 1,036.71 | +130.16 | +10.05 | 0 | 9,899.75 | 12,825.77 | 0 |
| Full one-hot OLS | Cook sensitivity | 828.9 | 817.00 | 888.59 | +71.58 | +11.33 | 0 | 6,780.92 | 7,855.95 | 0 |
| Variant-augmented score OLS | Cook sensitivity | 702.8 | 668.50 | 679.25 | +10.75 | -4.16 | 4 | 3,583.50 | 3,628.58 | 0 |
| AIC score OLS | Cook sensitivity | 717.1 | 668.86 | 678.83 | +9.97 | -4.29 | 4 | 3,586.29 | 3,649.10 | 0 |
| BIC score OLS | Cook sensitivity | 714.7 | 668.31 | 678.89 | +10.57 | -4.15 | 4 | 3,582.75 | 3,645.94 | 0 |
| BIC score OLS | Dollar-price sensitivity | 0.0 | 668.31 | 796.65 | +128.34 | +154.58 | 0 | 3,582.75 | 3,386.27 | 1,365 |
| AIC one-hot OLS | Cook sensitivity | 828.9 | 817.00 | 888.59 | +71.58 | +11.33 | 0 | 6,780.92 | 7,855.95 | 0 |
| BIC one-hot OLS | Cook sensitivity | 869.4 | 815.85 | 887.77 | +71.91 | +11.99 | 0 | 6,776.70 | 7,857.86 | 0 |

Coefficient changes below use a common basis from the full model-choice fit to make coefficients comparable. Changes are reported per original predictor standard deviation.

| Model | Largest shift | Change in log-price coefficient (standardised) |
|---|---:|---:|
| Full score OLS | log_carat_c | +0.1486 |
| Full one-hot OLS | log_volume | -0.0987 |
| Variant-augmented score OLS | log_carat_c | +0.1766 |
| AIC score OLS | log_carat_c | +0.1804 |
| BIC score OLS | log_carat_c | +0.1662 |
| AIC one-hot OLS | log_volume | -0.0987 |
| BIC one-hot OLS | log_volume | -0.0901 |

## Specification decision

Carry the Section 9 candidates into regularisation and stability analysis. Retain the main cleaning policy and reserve the Cook screen for sensitivity. Review log carat and log volume jointly when interpreting coefficients. The original dollar-versus-log benchmark and cubic checks are reported in [Section 7](carat_baseline.md) and [Section 9](ols_selection.md).
