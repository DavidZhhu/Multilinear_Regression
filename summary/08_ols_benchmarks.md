# Stage 8 · OLS benchmarks

Eight fixed benchmarks used the same 50 validation folds and scored the same 18,864 model-choice listings. The model ladder measured how much each predictor group adds beyond carat.

![Quality grades gave the largest drop in mean validation RMSE. The full candidate had lower overall error and improved on log-price carat-only OLS in the 2.5-carat-and-above band. Dollar-price carat-only OLS still had the lowest RMSE in that band.](figures/08_ols_benchmarks.png)

- **Quality carried most of the gain.** Adding linear cut, color, and clarity scores reduced mean fold RMSE by USD 697.57. Adding curvature reduced it by a further USD 70.79.
- **The last two steps gave smaller gains.** Dimensions reduced mean fold RMSE by USD 1.66, and interactions by USD 2.23. The 18-predictor candidate finished at USD 906.56 RMSE and USD 417.40 MAE.
- **Large diamonds remained difficult.** Among 44 listings of at least 2.5 carats, pooled RMSE was USD 9,899.75 for the full candidate, USD 16,171.76 for log-price carat-only OLS, and USD 4,295.78 for dollar-price carat-only OLS.

**Sources.** [Benchmark report](../reports/ols_benchmarks.md) · [Benchmark implementation](../src/benchmarks.py)
