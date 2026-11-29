# Modelling decision log

Spec section 2.3 requires a record of every modelling decision made after looking at validation results. Add an entry for each one, oldest first. No decision may draw on the final test set, which is evaluated once, after the model is locked.

## Entry format

### YYYY-MM-DD: short title

- **Decision:** what changed (term added or dropped, transformation, cleaning rule, hyperparameter grid, ...)
- **Evidence:** the validation output that prompted it (fold metrics, AIC/BIC, a diagnostic test, a plot)
- **Alternatives considered:** and why they were rejected
- **Seeds and data:** the seeds, folds and sample the evidence came from

## Log

No entries yet.
