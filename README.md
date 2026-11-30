# TCN-Based Temporal Learning for Cryptocurrency Pairs Trading

A research implementation of a cryptocurrency pairs-trading framework that combines **CAPM market filtering**, **Multifractal Detrended Cross-Correlation Analysis (MFDCCA)**, and a **Temporal Convolutional Network (TCN)**.

The project investigates whether a deep learning model can learn from the temporal evolution of multifractal cross-correlation features and use this information to support pairs-trading decisions.

The framework extends a conventional MFDCCA-based pairs-trading strategy by introducing a temporal-learning stage. Instead of relying only on the latest multifractal measurements, the TCN receives a sequence of historical features and learns patterns across time.

---

## 1. Research Objective

Traditional pairs trading identifies related assets and trades when their relative prices deviate from an expected relationship.

In this project, the relationship between cryptocurrency pairs is analyzed using multifractal cross-correlation features. A TCN is then used to examine how these features evolve over time.

The main research question is:

> Can a Temporal Convolutional Network learn useful temporal patterns from multifractal cross-correlation features and improve the selection of cryptocurrency pairs for trading?

The project evaluates this question through a comparison of the baseline MFDCCA strategy and several TCN-based selection experiments.

---

## 2. Framework Overview

The framework consists of three main stages:

1. **CAPM market filtering**
2. **MFDCCA feature extraction**
3. **TCN-based temporal learning**

Each stage has a different purpose.

### CAPM market filtering

Cryptocurrency returns may be influenced by broad market movements. CAPM-based filtering is applied to separate the market-related component from the asset returns.

The residual returns are used for subsequent pair analysis.

### MFDCCA feature extraction

MFDCCA measures cross-correlation between two time series across different temporal scales.

It provides information about the strength and structure of the relationship between two assets, including whether their cross-correlation behavior changes across scales.

### TCN temporal learning

The TCN receives a sequence of previously calculated MFDCCA features.

It learns temporal patterns in the feature sequence and produces a score used in the pair-selection experiments.

The TCN is not used to calculate multifractal features. MFDCCA performs feature extraction, while the TCN performs temporal learning.

---

## 3. Methodology

### 3.1 CAPM-Based Market Filtering

For each cryptocurrency, the return is modeled using a single-index market model:

\[
r_{i,t} = \alpha_i + \beta_i r_{m,t} + \epsilon_{i,t}
\]

where:

- \(r_{i,t}\) is the return of cryptocurrency \(i\) at time \(t\)
- \(r_{m,t}\) is the market proxy return
- \(\alpha_i\) is the asset-specific intercept
- \(\beta_i\) is the market sensitivity
- \(\epsilon_{i,t}\) is the residual return

The residual component is:

\[
\epsilon_{i,t}
=
r_{i,t}
-
\left(
\hat{\alpha}_i
+
\hat{\beta}_i r_{m,t}
\right)
\]

The residual returns are used to reduce the influence of broad market movements before calculating cross-correlation features.

The market proxy used in this implementation is the **S&P Cryptocurrency LargeCap Index**.

---

### 3.2 MFDCCA Feature Extraction

MFDCCA is used to analyze the cross-correlation structure of residual return series.

For each cryptocurrency pair, the method calculates multifractal characteristics over a rolling window.

The main features include:

| Feature | Description |
|---|---|
| \(H\) | Generalized cross-correlation scaling information |
| \(\Delta H\) | Difference between selected generalized scaling exponents |
| \(\Delta \alpha\) | Width of the multifractal spectrum |

These features describe different aspects of the relationship between two cryptocurrency return series.

The MFDCCA features are calculated before they are passed to the TCN.

---

### 3.3 What Is Deep Learning?

Deep learning is a type of machine learning that uses neural networks containing layers of learnable parameters.

A neural network receives input data, transforms it through a sequence of mathematical operations, and produces an output.

During training, the model compares its predictions with a target or learning objective. The difference is measured by a loss function.

The model then updates its parameters using backpropagation and an optimization algorithm.

In this project, the input data consists of historical MFDCCA features rather than raw cryptocurrency prices.

The purpose of deep learning is to learn temporal relationships among these features that may not be captured by considering only one observation.

---

## 4. What Is a Temporal Convolutional Network?

A **Temporal Convolutional Network (TCN)** is a neural network architecture designed to process sequential data.

TCNs use convolutional operations along the time dimension. They can learn patterns from previous observations while maintaining the chronological structure of the sequence.

TCNs are commonly used for time-series modeling, sequence prediction, and temporal feature learning.

### 4.1 Temporal Convolution

A temporal convolution applies learnable filters across a sequence.

For example, a filter can learn relationships among neighboring time steps:

\[
y_t = \sum_{j=0}^{k-1} w_j x_{t-j}
\]

where:

- \(x_t\) is the input at time \(t\)
- \(w_j\) are learnable filter weights
- \(k\) is the kernel size
- \(y_t\) is the resulting feature representation

The network learns which temporal patterns are useful through training.

### 4.2 Causal Convolution

Causal convolution ensures that the output at time \(t\) depends only on current and previous observations.

It does not use future information.

This is important for financial time-series modeling because a trading decision must not use data that would only become available later.

### 4.3 Dilated Convolution

Dilated convolution expands the spacing between filter elements.

Instead of examining only adjacent time steps, a dilated convolution can examine observations separated by larger intervals.

This allows the network to learn temporal patterns over a wider context without requiring an excessively deep network.

The implementation uses dilation settings:

\[
(1, 2, 4)
\]

These dilation levels allow the network to examine temporal relationships at different distances.

### 4.4 Residual Connections

Residual connections allow information to pass through a network block through an additional shortcut path.

They help preserve information and support the optimization of deeper neural networks.

The TCN architecture uses residual-style temporal blocks.

---

## 5. TCN Input and Feature Representation

The TCN does not receive raw cryptocurrency prices.

It receives sequences of MFDCCA features calculated from historical residual returns.

The input configuration uses:

- **Sequence length:** 8 time steps
- **Feature dimension:** 6
- **Input shape:** \(8 \times 6\)

Conceptually, the input is:

\[
X \in \mathbb{R}^{8 \times 6}
\]

Each row represents one historical time step, and each column represents a feature.

The sequence contains the most recent eight observations of the selected multifractal feature set.

### Important clarification

The TCN sequence length of eight time steps is different from the rolling window used to calculate MFDCCA.

The rolling MFDCCA window determines how much return history is used to estimate the multifractal features.

The TCN sequence length determines how many consecutive feature observations are provided to the neural network.

These are two separate temporal settings.

---

## 6. Why Combine MFDCCA and TCN?

MFDCCA and TCN serve complementary purposes.

MFDCCA provides interpretable statistical features describing the cross-correlation structure between two assets.

However, a single feature observation may not fully describe how the relationship has evolved.

The TCN examines a sequence of these feature observations and learns temporal patterns.

The combined framework therefore separates the process into:

- Statistical feature extraction
- Temporal representation learning
- Pair-selection experiments
- Trading strategy evaluation

This design allows the project to investigate whether temporal learning adds useful information beyond the original statistical features.

---

## 7. Experimental Configuration

The experiments use the following configuration.

| Parameter | Configuration |
|---|---|
| Market | Cryptocurrency |
| Market proxy | S&P Cryptocurrency LargeCap Index |
| Number of cryptocurrencies | 20 |
| Feature extraction | MFDCCA |
| Temporal model | TCN |
| Input sequence length | 8 |
| Input features | 6 |
| TCN channels | 16 |
| Dilation settings | (1, 2, 4) |
| Validation period | 2022 |
| Out-of-sample period | 2023–2025 |
| Pair selection | Top-k / score-based experiments |

The validation period is used for model and threshold selection.

The out-of-sample period is used to evaluate strategy performance.

The implementation also includes baseline and control experiments to examine whether the TCN-based selection procedure provides an advantage over the original strategy.

---

## 8. Experimental Results

The following results are taken from the current experiment logs.

### 8.1 Sharpe Ratio Comparison

| Strategy | Sharpe Ratio |
|---|---:|
| Baseline MFDCCA | 1.0869 |
| TCN Pooling | -0.9204 |
| TCN Gate | 1.0869 |
| Random Pooling | -1.2742 |
| Gate All | 1.0869 |

### 8.2 Trading Activity

The reported evaluation contains:

| Metric | Value |
|---|---:|
| Total weeks | 157 |
| Active weeks | 21 |
| Inactive weeks | 136 |
| Daily observations | 626 |

### 8.3 Interpretation

The current results do not demonstrate an improvement in Sharpe ratio from the TCN.

The TCN pooling experiment produced a negative Sharpe ratio, while the TCN gate matched the baseline result.

The gate-all control also matched the baseline, indicating that the gate experiment did not change the evaluated trading decisions in this configuration.

The random-pooling control performed worse than the baseline.

These findings suggest that the current TCN configuration has not established a reliable performance advantage over the baseline MFDCCA strategy.

The results are reported transparently rather than presenting the TCN as a successful performance enhancement.

Further investigation would be required to determine whether the model architecture, training objective, feature representation, or selection procedure can provide useful temporal information.

---

## 9. Research Contribution and Scope

This project investigates the integration of statistical multifractal features and temporal deep learning in a cryptocurrency pairs-trading framework.

The main methodological components are:

1. CAPM-based market filtering of cryptocurrency returns.
2. MFDCCA-based extraction of cross-correlation features.
3. Temporal learning from sequences of multifractal features using a TCN.
4. Comparison of baseline, TCN-based, and control strategies.
5. Out-of-sample evaluation of the resulting trading strategies.

The contribution is the experimental framework and investigation of temporal learning on multifractal cross-correlation features.

The current results should not be interpreted as evidence that the TCN improves trading performance.

---

## 10. Project Structure

The repository contains the implementation of the trading framework, feature extraction, temporal model, and experiment outputs.

The main components include:

| Component | Purpose |
|---|---|
| `main_tcn.py` | Main TCN experiment entry point |
| MFDCCA modules | Calculate multifractal cross-correlation features |
| CAPM modules | Market filtering and residual calculation |
| TCN modules | Temporal convolutional model |
| Trading strategy modules | Pair selection and strategy evaluation |
| `Result/` | Experiment outputs and result files |
| `README.md` | Project documentation |

File names may differ depending on the version of the repository.

---

## 11. Installation

Clone the repository:

```bash
git clone https://github.com/AniLabThapa/TCN-Pairs-Trading.git
cd TCN-Pairs-Trading
