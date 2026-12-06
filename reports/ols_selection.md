# Section 9 · Hierarchical AIC and BIC selection

All likelihood comparisons use log price and the same model-choice listings within each fit. AIC and BIC count the intercept and residual variance. Coefficient counts include the intercept. Validation errors are in dollars, with Duan smearing learned inside each fit.

Run `venv/bin/python -m src.selection` to reproduce this report, the ordered candidate specifications, and the detailed tables in `outputs/selection/`.

## Planned variant checks

Log RMSE uses the fitted log-price scale before smearing. A variant passes when its mean paired log RMSE gain exceeds one corrected standard error and its mean dollar RMSE and MAE increases stay within their respective corrected standard errors. Positive dollar changes indicate higher errors.

| Variant | Comparison | Log RMSE gain | Corrected SE | Dollar RMSE change | Corrected SE | Dollar MAE change | Corrected SE | Passes | Adopted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| log_carat_c_cu | Initial | +0.006883 | 0.000432 | -145.86 | 30.75 | -21.51 | 3.78 | Yes | Yes |
| carat_steps | Initial | +0.005415 | 0.000305 | -42.10 | 6.77 | -11.43 | 1.96 | Yes | No |
| clarity_x_color | Initial | +0.004333 | 0.000383 | -57.73 | 9.61 | -31.07 | 1.30 | Yes | No |
| carat_steps | Recheck | +0.002623 | 0.000305 | -24.68 | 6.67 | -14.34 | 1.40 | Yes | Yes |
| clarity_x_color | Recheck | +0.004001 | 0.000356 | -67.51 | 5.03 | -30.54 | 1.24 | Yes | Yes |

Variants admitted to score-model search: log_carat_c_cu, carat_steps, clarity_x_color.

## Whole model-choice fit and outer validation

The fit columns describe the candidates fitted on the full model-choice sample. Outer validation repeats variant checks and searches inside each outer training set, so the score for a selection procedure can include several formulas. The variant-augmented model keeps that fold's admitted pool intact. Fold variation is descriptive.

| Model | Terms | Coefficients | AIC | BIC | Adjusted R² | CV RMSE mean | CV RMSE SD | CV MAE mean | CV R² mean | Mean RMSE gap | Mean MAE gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full score OLS | 18 | 19 | -21,407.26 | -21,250.36 | 0.98175 | 906.56 | 63.78 | 417.40 | 0.94847 | +3.00 | +1.12 |
| Full one-hot OLS | 15 | 47 | -23,504.16 | -23,127.60 | 0.98370 | 817.00 | 49.22 | 394.81 | 0.95821 | +6.63 | +2.21 |
| Variant-augmented score OLS | 21 | 25 | -25,397.89 | -25,193.92 | 0.98524 | 668.50 | 21.31 | 351.01 | 0.97209 | +5.10 | +1.23 |
| AIC score OLS | 19 | 23 | -25,399.10 | -25,210.82 | 0.98524 | 668.77 | 21.29 | 351.14 | 0.97207 | +5.11 | +1.25 |
| BIC score OLS | 18 | 22 | -25,398.08 | -25,217.65 | 0.98523 | 668.78 | 21.23 | 351.19 | 0.97207 | +5.27 | +1.32 |
| AIC one-hot OLS | 15 | 47 | -23,504.16 | -23,127.60 | 0.98370 | 817.20 | 49.25 | 394.93 | 0.95819 | +6.77 | +2.26 |
| BIC one-hot OLS | 11 | 43 | -23,487.93 | -23,142.75 | 0.98368 | 817.23 | 49.28 | 395.15 | 0.95818 | +6.90 | +2.26 |

## Paired validation comparisons

Differences are candidate minus reference. Lower RMSE and MAE are better.

| Candidate | Reference | RMSE difference | Difference SD | RMSE folds improved | MAE difference | MAE folds improved |
|---|---:|---:|---:|---:|---:|---:|
| Full one-hot OLS | Full score OLS | -89.56 | 47.34 | 49 | -22.59 | 50 |
| Variant-augmented score OLS | Full score OLS | -238.05 | 56.77 | 50 | -66.39 | 50 |
| AIC score OLS | Full score OLS | -237.79 | 56.77 | 50 | -66.26 | 50 |
| BIC score OLS | Full score OLS | -237.77 | 56.70 | 50 | -66.21 | 50 |
| AIC score OLS | Variant-augmented score OLS | +0.26 | 0.29 | 6 | +0.13 | 6 |
| BIC score OLS | Variant-augmented score OLS | +0.28 | 0.67 | 14 | +0.18 | 14 |
| AIC one-hot OLS | Full one-hot OLS | +0.20 | 0.32 | 6 | +0.13 | 1 |
| BIC one-hot OLS | Full one-hot OLS | +0.23 | 1.47 | 26 | +0.34 | 5 |

## Whole-sample search paths

The first entry in each path is its candidate pool.

| Model | Step | Removed term | Coefficients | AIC | BIC |
|---|---:|---:|---:|---:|---:|
| AIC score OLS | 0 | — | 25 | -25,397.89 | -25,193.92 |
| AIC score OLS | 1 | table_c_sq | 24 | -25,398.92 | -25,202.79 |
| AIC score OLS | 2 | table_x_cut | 23 | -25,399.10 | -25,210.82 |
| BIC score OLS | 0 | — | 25 | -25,397.89 | -25,193.92 |
| BIC score OLS | 1 | table_c_sq | 24 | -25,398.92 | -25,202.79 |
| BIC score OLS | 2 | table_x_cut | 23 | -25,399.10 | -25,210.82 |
| BIC score OLS | 3 | table_c | 22 | -25,398.08 | -25,217.65 |
| AIC one-hot OLS | 0 | — | 47 | -23,504.16 | -23,127.60 |
| BIC one-hot OLS | 0 | — | 47 | -23,504.16 | -23,127.60 |
| BIC one-hot OLS | 1 | table_c_sq | 46 | -23,504.07 | -23,135.36 |
| BIC one-hot OLS | 2 | depth_c_sq | 45 | -23,500.11 | -23,139.24 |
| BIC one-hot OLS | 3 | lw_ratio | 44 | -23,494.99 | -23,141.97 |
| BIC one-hot OLS | 4 | depth_c | 43 | -23,487.93 | -23,142.75 |

## Selection frequency

Counts show how many of the 50 outer fits retained each term.

| Term | AIC score OLS | BIC score OLS | AIC one-hot OLS | BIC one-hot OLS |
|---|---:|---:|---:|---:|
| log_carat_c | 50 | 50 | 50 | 50 |
| log_carat_c_sq | 50 | 50 | 50 | 50 |
| log_volume | 50 | 50 | 50 | 49 |
| lw_ratio | 50 | 37 | 43 | 11 |
| depth_c | 50 | 50 | 48 | 24 |
| depth_c_sq | 50 | 50 | 35 | 10 |
| table_c | 43 | 9 | 50 | 40 |
| table_c_sq | 12 | 5 | 22 | 2 |
| cut_c | 50 | 50 | — | — |
| cut_c_sq | 50 | 46 | — | — |
| color_c | 50 | 50 | — | — |
| color_c_sq | 50 | 50 | — | — |
| clarity_c | 50 | 50 | — | — |
| clarity_c_sq | 50 | 50 | — | — |
| carat_x_cut | 50 | 47 | 50 | 50 |
| carat_x_color | 50 | 50 | 50 | 50 |
| carat_x_clarity | 50 | 50 | 50 | 50 |
| table_x_cut | 18 | 0 | 50 | 38 |
| log_carat_c_cu | 50 | 50 | — | — |
| carat_steps | 50 | 50 | — | — |
| clarity_x_color | 50 | 50 | — | — |
| cut | — | — | 50 | 50 |
| color | — | — | 50 | 50 |
| clarity | — | — | 50 | 50 |

## OLS fit diagnostics

The condition number uses the unstandardised training design with its intercept.

| Model | Residual SD (log price) | Condition number |
|---|---:|---:|
| Full score OLS | 0.13712 | 4,539.5 |
| Full one-hot OLS | 0.12961 | 4,346.0 |
| Variant-augmented score OLS | 0.12334 | 4,548.3 |
| AIC score OLS | 0.12334 | 2,876.5 |
| BIC score OLS | 0.12335 | 2,723.9 |
| AIC one-hot OLS | 0.12961 | 4,346.0 |
| BIC one-hot OLS | 0.12968 | 1,331.4 |

The ordered candidate formulas are in [ols_selection_specs.json](ols_selection_specs.json). The working tables include coefficients, every outer-fold score, each accepted search step, and the variant checks in the grouped inner folds. The final choice follows diagnostics and stability analysis.
