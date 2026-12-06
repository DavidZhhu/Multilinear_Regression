# Multiple linear regression for diamond prices

Predicting and explaining diamond prices with OLS, AIC/BIC selection and Ridge, Lasso and Elastic Net, following the project specification "Multiple Linear Regression for Diamond Price Modelling".

## Setup

Python 3.11 (built with 3.11.18).

```bash
python3.11 -m venv venv
venv/bin/pip install -r requirements-lock.txt
```

`requirements-lock.txt` is the exact environment (`pip freeze`); `requirements.txt` pins only the direct dependencies. After installing or upgrading anything, regenerate the lock file and update the pins.

Git keeps only the executable bit of file permissions, so after cloning make the raw data read-only again:

```bash
chmod 444 data/raw/diamonds.csv && chmod 555 data/raw
```

While `data/raw/` is read-only, Git cannot rewrite anything in it; if a checkout ever needs to, run `chmod u+w data/raw` first and restore 555 afterwards.

## Running

From the repo root:

```bash
venv/bin/python -m src.clean
```

This flags every raw row and writes `data/processed/diamonds_flagged.csv` and `reports/data_audit.md`. It stops before writing anything if a count differs from the plan's counts (`PLANNED_COUNTS` in `src/clean.py`, copied from `ANALYSIS_PLAN.md`). The split audit and nested fold allocation use all raw rows to reproduce the original price bands. Exploration, model fitting and tuning use the model-choice rows and folds from `load_model_choice()` and `load_cv_folds()`.

```bash
venv/bin/python -m src.split
```

This checks the committed sample split and cross-validation folds in `data/splits/` against a fresh computation and rewrites `reports/sample_split.md`. It never overwrites the split files.

```bash
venv/bin/python -m src.validation
```

This checks coverage and stone isolation in all 250 inner folds drawn within the 50 committed outer training sets. For model choice, use `ModelChoiceCV.evaluate()` with a dollar-predicting estimator. It returns listing-level validation predictions and outer-fold RMSE, MAE and R². With a parameter grid, it chooses settings by mean inner-fold dollar RMSE and returns the chosen settings for each outer fold. Use `price_pipeline()` to fit feature centring, optional preprocessing and selection, and log-price smearing on the training rows of each fit. The regularisation grid keys are `price__regressor__alpha` and, for Elastic Net, `price__regressor__l1_ratio`. Keep the same `validation_version` and vary `training_version` to compare cleaning rules on paired validation listings.

Record the final terms and transformations, tuning settings, and cleaning policy in `DECISIONS.md` before fitting on the significance sample. Section 13 uses that independent sample for clustered and HC3 inference. Section 14 refits the six locked models on model choice plus significance and scores them once on test. Use `dollar_metrics()` for overall errors and R² and `carat_band_metrics()` for errors and listing counts by carat band.

```bash
venv/bin/python -m src.eda
```

This explores the model-choice sample under the rules fixed in `reports/eda_hypotheses.md` (it refuses to run if they have changed) and writes `reports/eda.md`, its figures in `reports/figures/eda/`, `reports/model_choice_constants.json` and working tables in `outputs/eda/`. It takes about 20 seconds.

```bash
venv/bin/python -m src.baseline
```

This compares dollar-price and log-price OLS with the same centred log-carat predictor on the 50 committed model-choice folds. [The Section 7 report](reports/carat_baseline.md) gives paired fold scores and errors by carat band. Run the pipeline checks with `venv/bin/python -m unittest discover -s tests`.

```bash
venv/bin/python -m src.benchmarks
```

This runs the eight Section 8 benchmarks on those same folds. It writes the [OLS benchmark report](reports/ols_benchmarks.md) and the fold and subgroup score tables in `outputs/benchmarks/`. The report compares the incremental validation gains from quality grades, curvature, dimensions, and interactions.

```bash
venv/bin/python -m src.selection
```

This runs the predeclared variant checks and hierarchical AIC and BIC searches using model-choice data. The [selection report](reports/ols_selection.md) compares the fixed and selected models on the same outer folds. [The candidate specifications](reports/ols_selection_specs.json) list the ordered terms and columns for downstream fits. Detailed scores, search paths, coefficients, and inclusion frequencies are in `outputs/selection/`.

```bash
venv/bin/python -m src.diagnostics
```

This runs Section 10 on the saved OLS candidate formulas. The [diagnostic report](reports/ols_diagnostics.md) links the residual, collinearity, and influence results. Flagged listings and the paired Cook sensitivity scores are in `outputs/diagnostics/`.

## Layout

| Path | Contents |
|---|---|
| `data/raw/` | Original Kaggle CSV, unchanged and checksum-verified on load; provenance in `data/README.md` |
| `data/processed/` | Every raw row with its quality flags, written by `src/clean.py` (not committed) |
| `data/splits/` | The sample of every raw row and the CV folds of the model-choice sample, written once by `src/split.py`, committed and hash-locked |
| `src/config.py` | Paths, checksums of the raw data and the split files, and the base random seed |
| `src/data.py` | Loaders: `load_diamonds()` for the raw data, `load_flagged()` for the cleaning step's output, and `load_samples()`, `load_model_choice()` and `load_cv_folds()` for the split; `venv/bin/python -m src.data` prints the raw data's shape |
| `src/clean.py` | Cleaning rules, cleaning versions, extreme-value cut-offs and the data audit |
| `src/split.py` | The sample split and CV folds, their checks and the balance report |
| `src/validation.py` | Grouped repeated and nested CV, training-only pipelines, and dollar-price metrics |
| `src/baseline.py` | Section 7 carat-only OLS comparison and the baseline report |
| `src/benchmarks.py` | Section 8 fixed OLS benchmarks, paired fold scores, and subgroup errors |
| `src/selection.py` | Section 9 variant checks and hierarchical AIC and BIC selection |
| `src/diagnostics.py` | Section 10 OLS diagnostics and paired influence sensitivity fits |
| `src/terms.py` | The 18 candidate model terms and the three named variants; `venv/bin/python -m src.terms` prints and checks them |
| `src/features.py` | Builds the columns of the score model, the one-hot benchmark and the variants, with centring learned on training rows |
| `src/eda.py` | The exploration of the model-choice sample (guide section 5) |
| `ANALYSIS_PLAN.md` | Cleaning rules, samples, target, candidate terms and tests, fixed before exploring the data |
| `reports/` | Generated audit, split, exploration and carat baseline reports, plus the exploration's figures, constants and fixed hypotheses |
| `notebooks/` | Analysis notebooks |
| `outputs/` | Working tables and fitted objects (not committed) |
| `DECISIONS.md` | Log of modelling decisions made after looking at validation results |

## Reproducibility rules

- Never edit `data/raw/`; clean in code.
- Take every seed from `src/config.py`, and record any other seed in `DECISIONS.md`.
- Fit scalers, encoders and centring constants inside training folds only.
- Evaluate the test set once, after the model specification is locked.
