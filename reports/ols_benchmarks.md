# Section 8 · OLS benchmarks

Eight fixed benchmarks score the same 18,864 model-choice listings, once per repeat, on the 50 committed folds. Every OLS model has an intercept. Log-price predictions use a Duan smearing factor estimated in each training fold. All price errors are in USD.

Run `venv/bin/python -m src.benchmarks` to reproduce this report and the fold-level and subgroup tables in `outputs/benchmarks/`.

## Validation performance

Cells show mean ± sample SD [5th, 95th percentile] over the folds. The spread is descriptive.

| Model | Predictors | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Training mean | 0 | 4,003.89 ± 34.10 [3,949.11, 4,056.29] | 3,038.23 ± 12.94 [3,018.42, 3,057.53] | -0.0000 ± 0.0000 [-0.0001, -0.0000] |
| Training median | 0 | 4,289.52 ± 36.58 [4,229.82, 4,344.05] | 2,814.97 ± 13.92 [2,793.40, 2,835.78] | -0.1478 ± 0.0010 [-0.1494, -0.1460] |
| Carat-only OLS (dollars) | 1 | 2,071.63 ± 29.01 [2,024.31, 2,112.96] | 1,571.08 ± 14.86 [1,548.55, 1,594.62] | 0.7323 ± 0.0041 [0.7263, 0.7385] |
| Carat-only OLS (log) | 1 | 1,678.82 ± 120.37 [1,530.22, 1,901.32] | 852.61 ± 17.50 [828.62, 880.90] | 0.8232 ± 0.0264 [0.7744, 0.8548] |
| Carat plus quality | 4 | 981.24 ± 70.06 [889.19, 1,090.53] | 460.25 ± 8.75 [448.26, 475.56] | 0.9396 ± 0.0089 [0.9237, 0.9513] |
| Curved carat plus quality | 8 | 910.45 ± 68.32 [816.70, 1,009.39] | 419.52 ± 9.43 [407.87, 435.03] | 0.9480 ± 0.0079 [0.9355, 0.9584] |
| Carat, quality and dimensions | 14 | 908.79 ± 66.73 [816.57, 1,004.17] | 418.06 ± 9.01 [406.67, 431.54] | 0.9482 ± 0.0077 [0.9362, 0.9588] |
| Full candidate OLS | 18 | 906.56 ± 63.78 [812.90, 997.01] | 417.40 ± 8.73 [405.44, 430.85] | 0.9485 ± 0.0073 [0.9371, 0.9592] |

## Error distribution and generalisation gaps

Gaps are validation error minus training error in the same fold. Adjusted R² describes the training fit on its original target scale. Log RMSE compares log actual price and log dollar prediction and is undefined for folds containing non-positive predictions.

| Model | Median absolute error | Log RMSE | Folds with log RMSE | RMSE gap | MAE gap | Training adjusted R² |
|---|---:|---:|---:|---:|---:|---:|
| Training mean | 2,773.01 ± 12.99 [2,753.49, 2,794.68] | 1.1276 ± 0.0017 [1.1256, 1.1312] | 50 | -0.12 ± 42.63 [-68.51, 65.44] | -0.01 ± 17.28 [-26.67, 25.11] | — |
| Training median | 1,670.63 ± 5.37 [1,661.45, 1,680.55] | 1.0151 ± 0.0019 [1.0122, 1.0178] | 50 | -0.15 ± 45.72 [-74.79, 68.17] | -0.00 ± 17.40 [-26.96, 26.00] | — |
| Carat-only OLS (dollars) | 1,316.91 ± 14.68 [1,298.06, 1,339.99] | — | 0 | -0.02 ± 36.26 [-59.12, 51.72] | 0.08 ± 19.84 [-27.90, 33.27] | 0.7323 ± 0.0010 [0.7307, 0.7338] |
| Carat-only OLS (log) | 342.62 ± 6.31 [333.59, 355.31] | 0.2652 ± 0.0030 [0.2615, 0.2708] | 50 | -2.95 ± 149.76 [-186.19, 275.75] | 0.21 ± 21.49 [-29.53, 34.01] | 0.9329 ± 0.0004 [0.9324, 0.9336] |
| Carat plus quality | 186.19 ± 4.66 [179.68, 194.16] | 0.1473 ± 0.0025 [0.1431, 0.1515] | 50 | -1.43 ± 87.05 [-114.02, 134.71] | 0.27 ± 11.02 [-14.65, 19.53] | 0.9791 ± 0.0002 [0.9788, 0.9794] |
| Curved carat plus quality | 179.62 ± 4.58 [172.43, 187.00] | 0.1381 ± 0.0024 [0.1344, 0.1420] | 50 | 0.23 ± 80.96 [-113.32, 111.75] | 0.49 ± 11.56 [-14.24, 19.59] | 0.9816 ± 0.0002 [0.9813, 0.9819] |
| Carat, quality and dimensions | 179.08 ± 4.62 [171.89, 187.58] | 0.1386 ± 0.0030 [0.1341, 0.1434] | 50 | 1.26 ± 79.17 [-108.83, 109.24] | 0.87 ± 11.25 [-13.66, 19.00] | 0.9817 ± 0.0002 [0.9814, 0.9820] |
| Full candidate OLS | 178.59 ± 4.34 [172.60, 187.32] | 0.1384 ± 0.0030 [0.1338, 0.1430] | 50 | 3.00 ± 75.72 [-108.56, 106.78] | 1.12 ± 11.02 [-14.46, 18.97] | 0.9818 ± 0.0002 [0.9815, 0.9820] |

## Paired feature gains

A positive gain means the larger model lowered the error on the same validation rows.

| Added predictors | Mean RMSE gain | RMSE gain SD | RMSE folds improved | Mean MAE gain | MAE gain SD | MAE folds improved |
|---|---:|---:|---:|---:|---:|---:|
| Linear quality | +697.57 | 70.00 | 50 | +392.36 | 15.50 | 50 |
| Curvature | +70.79 | 22.74 | 50 | +40.73 | 4.02 | 50 |
| Dimensions | +1.66 | 5.70 | 38 | +1.46 | 1.39 | 44 |
| Interactions | +2.23 | 8.42 | 32 | +0.66 | 1.59 | 36 |
| All additions | +772.26 | 90.34 | 50 | +435.21 | 15.62 | 50 |

## Error by carat band

Errors pool validation predictions across repeats. Counts are unique listings within each band. A negative mean residual (actual minus prediction) indicates overprediction.

| Model | Carat band | Listings | RMSE | MAE | Mean residual |
|---|---:|---:|---:|---:|---:|
| Training mean | Under 1 | 12,195 | 2,563.72 | 2,365.45 | -2,303.33 |
| Training mean | 1 to under 1.5 | 4,451 | 3,034.19 | 2,243.84 | +2,160.44 |
| Training mean | 1.5 to under 2 | 1,428 | 7,512.43 | 6,881.56 | +6,877.21 |
| Training mean | 2 to under 2.5 | 746 | 11,273.84 | 10,939.28 | +10,939.28 |
| Training mean | 2.5 and above | 44 | 11,574.49 | 11,172.90 | +11,172.90 |
| Training median | Under 1 | 12,195 | 1,360.60 | 1,208.70 | -764.13 |
| Training median | 1 to under 1.5 | 4,451 | 4,269.21 | 3,701.34 | +3,699.65 |
| Training median | 1.5 to under 2 | 1,428 | 8,942.96 | 8,416.43 | +8,416.43 |
| Training median | 2 to under 2.5 | 746 | 12,772.70 | 12,478.42 | +12,478.42 |
| Training median | 2.5 and above | 44 | 13,066.22 | 12,711.87 | +12,711.87 |
| Carat-only OLS (dollars) | Under 1 | 12,195 | 1,371.57 | 1,174.74 | -243.86 |
| Carat-only OLS (dollars) | 1 to under 1.5 | 4,451 | 2,113.09 | 1,747.57 | -707.84 |
| Carat-only OLS (dollars) | 1.5 to under 2 | 1,428 | 3,524.99 | 2,719.99 | +1,930.52 |
| Carat-only OLS (dollars) | 2 to under 2.5 | 746 | 5,126.11 | 4,657.90 | +4,343.32 |
| Carat-only OLS (dollars) | 2.5 and above | 44 | 4,295.78 | 3,943.38 | +2,903.03 |
| Carat-only OLS (log) | Under 1 | 12,195 | 455.90 | 305.37 | -62.34 |
| Carat-only OLS (log) | 1 to under 1.5 | 4,451 | 2,012.28 | 1,466.96 | +351.49 |
| Carat-only OLS (log) | 1.5 to under 2 | 1,428 | 2,960.63 | 2,345.97 | +484.76 |
| Carat-only OLS (log) | 2 to under 2.5 | 746 | 3,444.60 | 2,579.89 | -1,666.31 |
| Carat-only OLS (log) | 2.5 and above | 44 | 16,171.76 | 12,629.53 | -12,629.53 |
| Carat plus quality | Under 1 | 12,195 | 247.16 | 168.39 | -41.55 |
| Carat plus quality | 1 to under 1.5 | 4,451 | 925.49 | 686.63 | +268.57 |
| Carat plus quality | 1.5 to under 2 | 1,428 | 1,594.35 | 1,250.04 | +116.51 |
| Carat plus quality | 2 to under 2.5 | 746 | 2,543.61 | 1,912.67 | -460.42 |
| Carat plus quality | 2.5 and above | 44 | 10,912.17 | 8,194.21 | -8,182.78 |
| Curved carat plus quality | Under 1 | 12,195 | 241.28 | 163.42 | -31.87 |
| Curved carat plus quality | 1 to under 1.5 | 4,451 | 899.31 | 617.77 | +252.07 |
| Curved carat plus quality | 1.5 to under 2 | 1,428 | 1,293.78 | 1,001.23 | -72.42 |
| Curved carat plus quality | 2 to under 2.5 | 746 | 2,454.08 | 1,873.42 | -604.21 |
| Curved carat plus quality | 2.5 and above | 44 | 10,146.52 | 7,815.66 | -7,681.95 |
| Carat, quality and dimensions | Under 1 | 12,195 | 240.88 | 162.99 | -31.64 |
| Carat, quality and dimensions | 1 to under 1.5 | 4,451 | 897.61 | 614.71 | +251.62 |
| Carat, quality and dimensions | 1.5 to under 2 | 1,428 | 1,288.09 | 996.31 | -74.51 |
| Carat, quality and dimensions | 2 to under 2.5 | 746 | 2,467.68 | 1,875.41 | -606.97 |
| Carat, quality and dimensions | 2.5 and above | 44 | 10,063.27 | 7,745.39 | -7,604.85 |
| Full candidate OLS | Under 1 | 12,195 | 240.51 | 162.68 | -29.87 |
| Full candidate OLS | 1 to under 1.5 | 4,451 | 872.00 | 606.90 | +236.70 |
| Full candidate OLS | 1.5 to under 2 | 1,428 | 1,296.65 | 996.00 | -133.24 |
| Full candidate OLS | 2 to under 2.5 | 746 | 2,530.02 | 1,918.06 | -579.37 |
| Full candidate OLS | 2.5 and above | 44 | 9,899.75 | 7,624.36 | -7,409.32 |

For the 44 listings at 2.5 carats and above, pooled RMSE was USD 16,171.76 for log-price carat-only OLS and USD 9,899.75 for the full candidate.

The subgroup table also covers carat quintiles, actual-price deciles, cut, color, clarity, audit flags, and extreme flags fitted inside each training fold. It gives counts, residual percentiles and signed error rates, including for the most expensive decile. Extreme flag membership can vary across repeats.
