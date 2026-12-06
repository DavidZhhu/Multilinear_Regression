# Stage 2 · Data and reproducibility

The project preserves the original Kaggle download and checks its SHA-256 before loading it. The source contains **53,940 listings** and **10 analysis variables**.

![The original CSV has 11 columns. The loader verifies its checksum and uses the row-number column as the index, leaving 10 variables.](figures/02_data_provenance.png)

| Role | Variables |
|---|---|
| Target | Price in US dollars |
| Size and proportions | Carat, x, y, z, depth and table |
| Ordered grades | Cut, color and clarity |

The Python version, dependency versions, seeds, and model decisions are recorded. Cleaning is scripted so the raw download can serve as the reproducible starting point.

**Sources.** [Data provenance](../data/README.md) · [Environment lock](../requirements-lock.txt) · [Decision log](../DECISIONS.md)
