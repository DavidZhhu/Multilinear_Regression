# Data provenance

## raw/diamonds.csv

The original download, kept unchanged (spec sections 2.1 and 2.3). It is read-only on disk, and `src.data.load_diamonds()` refuses to load it if its SHA-256 changes. Never edit it: all cleaning happens in code, which writes to `data/processed/` (not committed).

| Field | Value |
|---|---|
| Source | Kaggle dataset `shivam2503/diamonds`, https://www.kaggle.com/datasets/shivam2503/diamonds (the ggplot2 `diamonds` data) |
| Downloaded | 2026-11-29, 14:40 UTC |
| File | `diamonds.csv`, 3,192,560 bytes, file timestamp 2019-09-20 inside the download |
| SHA-256 | `fc2f171cc18eae2138d01dcca7179db3bb30ff047dceae4467a056d52133810a` |
| Shape as stored | 53,940 rows × 11 columns |
| Shape as loaded | 53,940 rows × 10 variables |

Check the hash with `shasum -a 256 data/raw/diamonds.csv`. The repo's `.gitattributes` stops Git from converting the file's line endings on checkout, which would change the hash.

## Differences from the published data dictionary

- The file has an extra unnamed first column holding row numbers 1 to 53,940 (R row names). It is not a variable; `load_diamonds()` uses it as the index.
- Nothing else differs: there are no missing values, the minimum and maximum of price, carat, x, y, z, depth and table equal the published ranges, and cut, color and clarity contain exactly the documented levels.
- The published ranges include impossible values (x, y or z equal to 0) and extreme ones (y = 58.9, z = 31.8). They are in the file as published; the cleaning step must flag them (spec section 4.2), not edit this file.

## splits/

Written once by `venv/bin/python -m src.split` on 2026-12-04, before any exploration, and committed. Later runs recompute the split and stop if it differs; they never overwrite these files. Their SHA-256 values are in `src/config.py`, and the loaders in `src/data.py` refuse files that differ. As with the raw data, `.gitattributes` stops Git from converting their line endings.

| File | Contents |
|---|---|
| `samples.csv` | `row_id`, `group_id` and `sample` (model_choice, significance or test) for all 53,940 raw rows |
| `cv_folds.csv` | `row_id`, `group_id` and the fold (0–4) in each of ten repeats, `repeat_0` to `repeat_9`, for the 18,879 raw model-choice rows |

The method and the balance checks are in `reports/sample_split.md`.
