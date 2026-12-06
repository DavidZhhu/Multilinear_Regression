# Stage 6 · Sample split and validation

The project assigns each raw listing once, balancing ten price bands while keeping identified stones together. The chart shows the counts after the main cleaning rules are applied.

![The main data split contains 18,864 model-choice listings, 18,864 significance listings and 16,173 test listings. Model choice uses 50 outer folds, with five inner folds in each outer training set.](figures/06_sample_split.png)

Model choice uses five folds across ten repeats. Nested validation uses five additional inner folds in each outer training set for tuning. The validation code checks coverage and stone isolation and fits preprocessing within training partitions.

All 250 inner folds were verified. The significance sample is reserved for the locked OLS specification, and the test sample is reserved for the final scoring pass.

**Sources.** [Split and balance report](../reports/sample_split.md) · [Validation implementation](../src/validation.py)
