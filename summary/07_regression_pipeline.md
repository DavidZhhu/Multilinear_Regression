# Stage 7 · Regression pipeline and carat baseline

Two OLS baselines used the same centred log-carat predictor and the same **50 validation folds**. The log-price fit converted predictions to dollars using a smearing factor estimated from each training fold.

![The log-price fit lowered mean MAE and RMSE across all 50 folds. Its RMSE exceeded the dollar-price fit’s in the 2.5-and-above carat band, which contains 44 listings.](figures/07_carat_baseline.png)

- **Across folds.** Log price lowered MAE and RMSE in all 50 folds. Mean MAE fell from USD 1,571.08 to USD 852.61, and mean RMSE fell from USD 2,071.63 to USD 1,678.82.
- **Largest diamonds.** At 2.5 carats and above, pooled RMSE reached USD 16,171.76 with the log-price fit and USD 4,295.78 with the dollar-price fit. The log-price model overpredicted strongly in this 44-listing band.
- **Pipeline checks.** The 18-column score and 46-column one-hot designs were verified. Changing first-fold validation prices left both fitted models and their predictions unchanged.

**Sources.** [Baseline report with all fold scores](../reports/carat_baseline.md) · [Baseline implementation](../src/baseline.py) · [Pipeline checks](../tests/test_baseline.py)
