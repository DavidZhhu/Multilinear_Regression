# Stage 5 · Exploratory analysis

The exploratory analysis used **18,864 listings representing 15,185 identified stones** from the model-choice sample. It evaluated the hypotheses fixed before exploration and used 500 bootstrap resamples of stones for descriptive intervals.

![The project’s EDA figure showing the relationship between price and carat, including its shape on logarithmic scales.](../reports/figures/eda/fig04_price_carat.png)

| Finding | What it informs |
|---|---|
| Carat and measured volume carry very similar size information. | Check collinearity and compare shrinkage. |
| Color and clarity grade steps show uneven price associations. | Compare ordered scores with one-hot encoding. |
| Residual spread is more even on the log scale, and repeated listings share unexplained price. | Continue evaluating the log target and use stone-clustered inference. |
| Prices stop at USD 18,823, and only 44 model-choice listings reach 2.5 carats. | Report large-diamond errors separately. This pattern was identified after the planned exploration. |

**Sources.** [Exploratory report](../reports/eda.md) · [Frozen hypotheses and verdict rules](../reports/eda_hypotheses.md)
