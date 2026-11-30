# Temporal Learning of Multifractal Cross-Correlation Features for Cryptocurrency Pairs Trading with CAPM Filtering

A research implementation of a cryptocurrency pairs-trading framework that combines **CAPM market filtering**, **multifractal cross-correlation features**, and a **Temporal Convolutional Network (TCN)** for learning from the temporal evolution of pair characteristics.

This repository extends the MFDCCA-based framework by introducing a temporal-learning stage. The TCN uses sequences of previously computed multifractal features to evaluate candidate cryptocurrency pairs. It is designed as an additional temporal filter, rather than a replacement for the underlying MFDCCA methodology.

## Research Overview

Cryptocurrency returns contain both market-wide movements and asset-specific dynamics. The framework first removes the common market component using a single-index market model. MFDCCA is then applied to market-filtered residual returns to characterize nonlinear, scale-dependent cross-correlation structure between cryptocurrency pairs.

The TCN extension adds temporal context: instead of relying only on a single week's feature values, the model receives a sequence of recent multifractal features and learns patterns across time.

## Research Pipeline

```text
Cryptocurrency Prices
        |
        v
Return Series
        |
        v
Single-Index Market Model (CAPM Filtering)
        |
        v
Market-Filtered Residual Returns
        |
        v
Rolling MFDCCA Feature Extraction
        |
        +--> Generalized Hurst / dependence features
        +--> Multifractal spectrum differences
        +--> Feature changes over time
        |
        v
Temporal Feature Sequences
        |
        v
Temporal Convolutional Network (TCN)
        |
        v
Pair Ranking / Temporal Gate
        |
        v
Pairs-Trading Strategy
        |
        v
Out-of-Sample Evaluation
