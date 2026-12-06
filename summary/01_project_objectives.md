# Stage 1 · Project objectives

The project asks how accurately a linear model predicts diamond prices and which characteristics are associated with price after accounting for the other predictors.

![Diamond listing data feeds linear regression for two goals: predicting prices on unseen listings and estimating conditional associations.](figures/01_project_objectives.png)

| Question | Evidence the project calls for |
|---|---|
| How much does each predictor group add? | Validation errors for models that add quality and dimensions to carat. |
| Does a more complex model generalise? | Paired validation errors, stability across folds, and a final held-out test. |
| How large are the estimated effects? | Independent inference with robust intervals and realistic price contrasts. |

The design uses observational listings. Interpret effects as conditional associations among the recorded variables.

**Sources.** [Project README](../README.md) · [Research questions and evidence](../ANALYSIS_PLAN.md#1-questions-and-evidence)
