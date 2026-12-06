# Stage 4 · Cleaning and data quality

The scripted audit flagged **21,034 raw listings**. The main policy excluded **39** and retained **53,901** for modelling.

![Of 53,940 raw listings, 53,901 were kept, including 20,995 flagged listings. The 39 exclusions comprise 20 with zero dimensions and 19 with inconsistent dimensions.](figures/04_cleaning_flow.png)

The audit found **20,940 raw listings** in **10,419 repeat-listing groups**. The grouping matches equivalent x and y measurements in either order and allows price and cut to differ. These groups stay together in every split. More permissive cleaning and removal of extra exact copies are available as sensitivity policies.

**Sources.** [Data audit](../reports/data_audit.md) · [Cleaning script](../src/clean.py)
