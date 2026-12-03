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

This flags every raw row and writes `data/processed/diamonds_flagged.csv` and `reports/data_audit.md`. It stops before writing anything if a count differs from the plan's counts (`PLANNED_COUNTS` in `src/clean.py`, copied from `ANALYSIS_PLAN.md`). Later steps read the flagged rows with `load_flagged()` from `src/data.py`.

## Layout

| Path | Contents |
|---|---|
| `data/raw/` | Original Kaggle CSV, unchanged and checksum-verified on load; provenance in `data/README.md` |
| `data/processed/` | Every raw row with its quality flags, written by `src/clean.py` (not committed) |
| `src/config.py` | Paths, the raw-data checksum and the base random seed |
| `src/data.py` | `load_diamonds()` for the raw data and `load_flagged()` for the cleaning step's output; `venv/bin/python -m src.data` prints the raw data's shape |
| `src/clean.py` | Cleaning rules, cleaning versions, extreme-value cut-offs and the data audit |
| `src/terms.py` | The 18 candidate model terms; `venv/bin/python -m src.terms` prints and checks them |
| `ANALYSIS_PLAN.md` | Cleaning rules, samples, target, candidate terms and tests, fixed before exploring the data |
| `reports/` | Generated reports that are committed: `data_audit.md` |
| `notebooks/` | Analysis notebooks |
| `outputs/` | Figures, tables and fitted objects (not committed) |
| `DECISIONS.md` | Log of modelling decisions made after looking at validation results |

## Reproducibility rules

- Never edit `data/raw/`; clean in code.
- Take every seed from `src/config.py`, and record any other seed in `DECISIONS.md`.
- Fit scalers, encoders and centring constants inside training folds only.
- Evaluate the test set once, after the model specification is locked.
