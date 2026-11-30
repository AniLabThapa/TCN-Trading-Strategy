# TCN-Based Temporal Learning for Cryptocurrency Pairs Trading

A research project exploring whether **deep learning with a Temporal Convolutional Network (TCN)** can learn useful temporal patterns from **multifractal cross-correlation features** for cryptocurrency pairs trading.

The project builds on a CAPM-filtered MFDCCA framework. Rather than replacing the original market-filtering and multifractal analysis, the TCN is introduced as an additional temporal-learning component that evaluates sequences of pair features.

> **Research question:** Can a deep learning model learn from the recent evolution of multifractal pair features and use that temporal information to rank or filter candidate pairs?

---

## 1. Project at a Glance

The framework combines three main ideas:

| Component | What it does | Why it is used |
|---|---|---|
| CAPM / single-index market filtering | Removes the estimated common market component from each cryptocurrency return | Helps focus the analysis on asset-specific return dynamics |
| MFDCCA | Measures cross-correlation characteristics across time scales and fluctuation orders | Captures dependence patterns that ordinary correlation may not describe |
| TCN | Learns patterns from sequences of recent MFDCCA features | Adds temporal context to pair evaluation |

The overall workflow is:

```text
Cryptocurrency prices
        |
        v
Calculate returns
        |
        v
CAPM / single-index market filtering
        |
        v
Market-filtered residual returns
        |
        v
Rolling MFDCCA feature extraction
        |
        v
Build a sequence of recent pair features
        |
        v
Temporal Convolutional Network (TCN)
        |
        v
Pair score / ranking / temporal gate
        |
        v
Pairs-trading strategy
        |
        v
Out-of-sample performance evaluation
