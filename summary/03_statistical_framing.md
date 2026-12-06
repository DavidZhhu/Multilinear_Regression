# Stage 3 · Statistical framing

The analysis plan fixed the starting formula and evidence rules before exploration. The inference target is **log price**. Prediction errors are evaluated in dollars.

![The 18-term score model and the one-hot benchmark feed model choice. After the specification is locked, significance and final-test analyses use separate samples.](figures/03_analysis_design.png)

| Candidate design | Terms | Coefficients including intercept |
|---|---:|---:|
| Ordered scores | 18 | 19 |
| One-hot grades | 15 grouped terms | 47 |

The score model covers size, proportions, quality grades, curvature and four interactions. Squares and interactions keep their required main effects. The inference plan uses stone-clustered uncertainty and reports HC3 alongside it.

**Sources.** [Analysis plan](../ANALYSIS_PLAN.md) · [Candidate term definitions](../src/terms.py)
