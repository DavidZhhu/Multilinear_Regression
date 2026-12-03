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

## Layout

| Path | Contents |
|---|---|
| `data/raw/` | Original Kaggle CSV, unchanged and checksum-verified on load; provenance in `data/README.md` |
| `data/processed/` | Output of the scripted cleaning step (not committed) |
| `src/config.py` | Paths, the raw-data checksum and the base random seed |
| `src/data.py` | `load_diamonds()`; `venv/bin/python -m src.data` (from the repo root) prints the data's shape |
| `src/terms.py` | The 18 candidate model terms; `venv/bin/python -m src.terms` prints and checks them |
| `ANALYSIS_PLAN.md` | Cleaning rules, samples, target, candidate terms and tests, fixed before exploring the data |
| `notebooks/` | Analysis notebooks |
| `outputs/` | Figures, tables and fitted objects (not committed) |
| `DECISIONS.md` | Log of modelling decisions made after looking at validation results |

## Reproducibility rules

- Never edit `data/raw/`; clean in code.
- Take every seed from `src/config.py`, and record any other seed in `DECISIONS.md`.
- Fit scalers, encoders and centring constants inside training folds only.
- Evaluate the test set once, after the model specification is locked.
