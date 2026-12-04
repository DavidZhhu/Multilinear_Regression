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

This flags every raw row and writes `data/processed/diamonds_flagged.csv` and `reports/data_audit.md`. It stops before writing anything if a count differs from the plan's counts (`PLANNED_COUNTS` in `src/clean.py`, copied from `ANALYSIS_PLAN.md`). `src/split.py` and `load_model_choice()` read these rows with `load_flagged()` from `src/data.py`, which returns all three samples; until the model is locked, later steps use only `load_model_choice()` and `load_cv_folds()`.

```bash
venv/bin/python -m src.split
```

This checks the committed sample split and cross-validation folds in `data/splits/` against a fresh computation and rewrites `reports/sample_split.md`. It never overwrites the split files.

```bash
venv/bin/python -m src.eda
```

This explores the model-choice sample under the rules fixed in `reports/eda_hypotheses.md` (it refuses to run if they have changed) and writes `reports/eda.md`, its figures in `reports/figures/eda/`, `reports/model_choice_constants.json` and working tables in `outputs/eda/`. It takes about 20 seconds. Exploration and model choice read only the model-choice sample, with `load_model_choice()` and `load_cv_folds()` from `src/data.py`.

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
| `src/terms.py` | The 18 candidate model terms and the three named variants; `venv/bin/python -m src.terms` prints and checks them |
| `src/features.py` | Builds the columns of the score model, the one-hot benchmark and the variants, with centring learned on training rows |
| `src/eda.py` | The exploration of the model-choice sample (guide section 5) |
| `ANALYSIS_PLAN.md` | Cleaning rules, samples, target, candidate terms and tests, fixed before exploring the data |
| `reports/` | Committed reports: `data_audit.md`, `sample_split.md` and `eda.md` with its figures in `figures/eda/` and the constants it learned in `model_choice_constants.json` (all generated), and `eda_hypotheses.md`, the exploration's rules, fixed before it ran |
| `notebooks/` | Analysis notebooks |
| `outputs/` | Working tables and fitted objects (not committed) |
| `DECISIONS.md` | Log of modelling decisions made after looking at validation results |

## Reproducibility rules

- Never edit `data/raw/`; clean in code.
- Take every seed from `src/config.py`, and record any other seed in `DECISIONS.md`.
- Fit scalers, encoders and centring constants inside training folds only.
- Evaluate the test set once, after the model specification is locked.
