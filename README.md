# TCN-Based Temporal Learning for Cryptocurrency Pairs Trading

A research implementation of a cryptocurrency pairs-trading framework combining **CAPM-based market filtering**, **Multifractal Detrended Cross-Correlation Analysis (MFDCCA)**, and a **Temporal Convolutional Network (TCN)**.

This project investigates whether deep learning can learn temporal patterns from multifractal cross-correlation features and use the learned representations to support cryptocurrency pair selection. The framework extends an MFDCCA-based pairs-trading strategy by introducing a temporal-learning stage: instead of relying only on the latest statistical features, the TCN receives a sequence of historical feature observations and learns patterns across time.

> **Research Status:** This project is designed for academic research and experimental evaluation. Current results do not establish that the TCN improves baseline trading performance.

---

## Table of Contents

- [1. Research Objective](#1-research-objective)
- [2. Framework Overview](#2-framework-overview)
- [3. Mathematical Methodology](#3-mathematical-methodology)
  - [3.1 Price-to-Return Transformation](#31-price-to-return-transformation)
  - [3.2 CAPM-Based Market Filtering](#32-capm-based-market-filtering)
  - [3.3 MFDCCA Feature Extraction](#33-mfdcca-feature-extraction)
- [4. Deep Learning: Role in This Project](#4-deep-learning-role-in-this-project)
- [5. Temporal Convolutional Network (TCN)](#5-temporal-convolutional-network-tcn)
  - [5.1 Temporal Convolution](#51-temporal-convolution)
  - [5.2 Causal Convolution](#52-causal-convolution)
  - [5.3 Dilated Convolution](#53-dilated-convolution)
  - [5.4 Receptive Field](#54-receptive-field)
  - [5.5 Residual Connections](#55-residual-connections)
- [6. TCN Input Representation](#6-tcn-input-representation)
- [7. Combining MFDCCA and TCN](#7-combining-mfdcca-and-tcn)
- [8. Experimental Configuration](#8-experimental-configuration)
- [9. Experimental Results](#9-experimental-results)
- [10. Research Contribution and Scope](#10-research-contribution-and-scope)
- [11. Project Structure](#11-project-structure)
- [12. Installation](#12-installation)
- [13. Running the Experiments](#13-running-the-experiments)
- [14. Reproducibility](#14-reproducibility)
- [15. Related Publication](#15-related-publication)
- [16. Citation](#16-citation)
- [17. Disclaimer](#17-disclaimer)

---

## 1. Research Objective

Pairs trading is a relative-value strategy that identifies two assets whose prices or returns exhibit a sufficiently stable relationship. When that relationship deviates from its estimated behavior, a strategy may take positions in the two assets expecting reversion toward the historical pattern.

In this project, cryptocurrency pairs are analyzed using multifractal cross-correlation features computed from market-filtered returns, and a Temporal Convolutional Network (TCN) is used to model the temporal evolution of these features.

**Research Question:**
> Can a Temporal Convolutional Network learn useful temporal patterns from multifractal cross-correlation features and improve the selection of cryptocurrency pairs for trading?

The framework evaluates this question by comparing the baseline MFDCCA strategy against TCN-based selection experiments and control strategies.

---

## 2. Framework Overview

The pipeline consists of four main stages evaluated via backtesting:

1. **CAPM-based market filtering**
2. **MFDCCA feature extraction**
3. **TCN-based temporal learning**
4. **Pair selection and trading strategy evaluation**

```text
Cryptocurrency Price Data
          |
          v
    Return Calculation
          |
          v
 CAPM-Based Market Filtering
          |
          v
    Residual Return Series
          |
          v
 MFDCCA Feature Extraction
          |
          v
 Historical Feature Sequences
          |
          v
 Temporal Convolutional Network
          |
          v
 TCN-Based Pair Selection
          |
          v
 Trading Strategy Evaluation
          |
          v
 Out-of-Sample Performance
```

| Stage | Purpose |
| :--- | :--- |
| CAPM filtering | Reduce broad market-driven return movements |
| MFDCCA | Extract cross-correlation and multifractal features across scales |
| TCN | Learn temporal patterns from sequences of historical feature observations |
| Pair selection | Apply model outputs within the configured selection experiment |
| Backtesting | Evaluate strategy performance under specified assumptions |

---

## 3. Mathematical Methodology

### 3.1 Price-to-Return Transformation

Let $P_{i,t}$ denote the price of cryptocurrency $i$ at time $t$. The logarithmic return is defined as:

$$r_{i,t} = \ln\left(\frac{P_{i,t}}{P_{i,t-1}}\right)$$

where:
- $P_{i,t}$ is the price of asset $i$ at time $t$,
- $P_{i,t-1}$ is the price of asset $i$ at time $t-1$,
- $r_{i,t}$ is the continuously compounded (log) return.

### 3.2 CAPM-Based Market Filtering

To reduce broad market co-movement before analyzing pair cross-correlations, the framework applies a single-index market model based on CAPM:

$$r_{i,t} = \alpha_i + \beta_i r_{m,t} + \epsilon_{i,t}$$

where:
- $r_{i,t}$ is the return of cryptocurrency $i$,
- $r_{m,t}$ is the market proxy return,
- $\alpha_i$ is the asset-specific intercept,
- $\beta_i$ is the market sensitivity (beta),
- $\epsilon_{i,t}$ is the residual return.

Using parameters estimated over the selected historical window, the residual return series is computed as:

$$\epsilon_{i,t} = r_{i,t} - \left(\hat{\alpha}_i + \hat{\beta}_i r_{m,t}\right)$$

#### Market Proxy

This implementation uses the **S&P Cryptocurrency LargeCap Index** as the market proxy $r_{m,t}$. The resulting residual returns $\epsilon_{i,t}$ serve as inputs to MFDCCA.

### 3.3 MFDCCA Feature Extraction

Multifractal Detrended Cross-Correlation Analysis (MFDCCA) examines cross-correlations between two non-stationary series across multiple temporal scales. For a pair of assets $(i, j)$, MFDCCA operates on their CAPM-filtered residual returns $\epsilon_{i,t}$ and $\epsilon_{j,t}$.

#### Step 1: Construct Cumulative Profiles

For a residual return series $\epsilon_t$ with mean $\bar{\epsilon}$, the cumulative profile is:

$$Y(k) = \sum_{t=1}^{k} \left(\epsilon_t - \bar{\epsilon}\right)$$

where $k$ indexes time. Profiles are partitioned into segments of length $s$.

#### Step 2: Detrend Each Segment

Within each segment, a polynomial trend is fitted and subtracted to remove local trends, and local covariance is computed from the detrended profiles.

#### Step 3: Calculate the $q$-Order Fluctuation Function

Aggregating detrended covariances across segments yields the $q$-order cross-fluctuation function, whose power-law scaling behavior is expressed as:

$$F_{xy}(q, s) \propto s^{h_{xy}(q)}$$

where:
- $q$ is the moment order,
- $s$ is the scale (segment length),
- $F_{xy}(q, s)$ is the $q$-order cross-fluctuation function,
- $h_{xy}(q)$ is the generalized cross-correlation scaling exponent.

Variation of $h_{xy}(q)$ across $q$ indicates multifractal cross-correlation structure.

#### Step 4: Extract Multifractal Features

| Feature | Definition / Role |
| :--- | :--- |
| $H$ | Selected generalized cross-correlation scaling exponent |
| $\Delta H$ | Difference between selected generalized scaling exponents |
| $\Delta\alpha$ | Width of the multifractal singularity spectrum |

The generalized exponent $h_{xy}(q)$ relates to the mass exponent $\tau_{xy}(q)$ via:

$$\tau_{xy}(q) = q h_{xy}(q) - 1$$

Via the Legendre transform, the singularity strength (Hölder exponent) $\alpha(q)$ and multifractal spectrum $f(\alpha)$ are:

$$\alpha(q) = \frac{d\tau_{xy}(q)}{dq}$$

$$f(\alpha) = q\alpha - \tau_{xy}(q)$$

The spectrum width is defined as:

$$\Delta\alpha = \alpha_{\max} - \alpha_{\min}$$

where a wider $\Delta\alpha$ reflects a broader range of scaling behavior across moment orders. Exact feature sets and numerical estimates depend on the configured moment orders $q$ and scales $s$.

---

## 4. Deep Learning: Role in This Project

A neural network layer transforms its input through a parameterized linear mapping followed by a nonlinear activation function:

$$\mathbf{h}^{(l)} = \sigma\left(\mathbf{W}^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\right)$$

where:
- $\mathbf{h}^{(l-1)}$ is the input to layer $l$,
- $\mathbf{W}^{(l)}$ is the learnable weight matrix,
- $\mathbf{b}^{(l)}$ is the bias vector,
- $\sigma$ is a nonlinear activation function,
- $\mathbf{h}^{(l)}$ is the layer output.

Parameters $\theta$ are updated by minimizing a loss function $\mathcal{L}$ via gradient-based optimization (e.g., backpropagation):

$$\theta_{k+1} = \theta_k - \eta \nabla_{\theta}\mathcal{L}(\theta_k)$$

where $\eta$ is the learning rate. Rather than consuming raw prices directly, the network takes sequences of historical MFDCCA features to learn temporal representations of cross-correlation dynamics.

---

## 5. Temporal Convolutional Network (TCN)

A TCN applies 1D convolutions along the temporal axis to capture sequential dependencies across historical feature observations.

### 5.1 Temporal Convolution

A basic 1D temporal convolution with kernel size $K$ and weights $w_j$ is:

$$y_t = \sum_{j=0}^{K-1} w_j x_{t-j}$$

where $x_t$ is the input at time $t$ and $y_t$ is the output at time $t$, generalized across multiple input features and output channels.

### 5.2 Causal Convolution

To prevent look-ahead leakage in financial time series, causal convolution restricts outputs at time $t$ to inputs at time $t$ or earlier:

$$y_t = \sum_{j=0}^{K-1} w_j x_{t - d j}$$

where $d$ is the dilation factor.

### 5.3 Dilated Convolution

Increasing the dilation factor $d$ spaces filter taps across time ($d=1$ adjacent steps, $d=2$ skipping one step, $d=4$ skipping three steps). This configuration uses:

$$d \in \{1, 2, 4\}$$

enabling multi-scale temporal coverage without excessive depth.

### 5.4 Receptive Field

For a stack of $L$ convolutional layers with kernel size $K$ and dilations $d_1, d_2, \ldots, d_L$ (one convolution per dilation level), the theoretical receptive field $R$ is:

$$R = 1 + (K - 1)\sum_{l=1}^{L} d_l$$

For example, with $K = 3$ and dilations $(1, 2, 4)$:

$$R = 1 + (3 - 1)(1 + 2 + 4) = 1 + 14 = 15$$

If a temporal block contains multiple convolutional layers per dilation level, $R$ accounts for every convolutional layer in the block. Note that in this setup the input sequence length is fixed at $8$ time steps, bounding the actual historical window fed into the model at each step.

### 5.5 Residual Connections

Residual blocks add a skip connection around a transformation $\mathcal{F}(\mathbf{x})$:

$$\mathbf{z} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$$

(with a projection on $\mathbf{x}$ when channel dimensions change), aiding gradient flow and training stability.

---

## 6. TCN Input Representation

Each model input is a sequence of $T = 8$ consecutive feature observations with $F = 6$ features per step:

$$\mathbf{X} \in \mathbb{R}^{T \times F}, \qquad \mathbf{X} \in \mathbb{R}^{8 \times 6}$$

**MFDCCA Rolling Window vs. TCN Sequence Length:**
- The **MFDCCA rolling window** sets how many historical return observations are used to estimate each multifractal feature point.
- The **TCN sequence length** ($T=8$) sets how many consecutive feature observations form one input sequence to the network.

Thus, an 8-step TCN input does not mean MFDCCA is estimated from only 8 days of returns.

---

## 7. Combining MFDCCA and TCN

MFDCCA summarizes cross-correlation and multifractal scaling at a given point, while the TCN models how those summary statistics evolve across consecutive windows. Separating feature extraction, temporal representation learning, pair selection, and backtesting allows controlled evaluation of whether temporal sequence modeling adds signal beyond static statistical features.

---

## 8. Experimental Configuration

| Parameter | Configuration |
| :--- | :--- |
| Asset class | Cryptocurrency |
| Market proxy | S&P Cryptocurrency LargeCap Index |
| Universe size | 20 cryptocurrencies |
| Statistical feature method | MFDCCA |
| Temporal model | TCN |
| TCN sequence length ($T$) | 8 |
| Input feature dimension ($F$) | 6 |
| TCN channels | 16 |
| Dilation factors | $(1, 2, 4)$ |
| Validation period | 2022 |
| Out-of-sample period | 2023–2025 |
| Pair-selection experiments | TCN pooling and TCN gating |
| Evaluation method | Trading strategy backtest |

The **validation period (2022)** is used for model or threshold selection, and the **out-of-sample period (2023–2025)** is used for final strategy evaluation.

---

## 9. Experimental Results

### 9.1 Sharpe Ratio Comparison

| Strategy | Sharpe Ratio |
| :--- | ---: |
| Baseline MFDCCA | 1.0869 |
| TCN Pooling | -0.9204 |
| TCN Gate | 1.0869 |
| Random Pooling | -1.2742 |
| Gate All | 1.0869 |

### 9.2 Trading Activity

| Metric | Value |
| :--- | ---: |
| Total weeks | 157 |
| Active weeks | 21 |
| Inactive weeks | 136 |
| Daily observations | 626 |

### 9.3 Interpretation

Current results do not show an out-of-sample Sharpe ratio improvement from adding the TCN:
- **TCN Pooling** yielded a negative Sharpe ratio (`-0.9204`), performing better than **Random Pooling** (`-1.2742`) but below **Baseline MFDCCA** (`1.0869`).
- **TCN Gate** and **Gate All** both matched **Baseline MFDCCA** (`1.0869`), indicating that gating did not change evaluated trading decisions under this configuration.

Further experimentation—such as alternative targets, loss functions, feature sets, sequence lengths, or selection rules—is required to assess whether temporal TCN representations can improve pair selection.

---

## 10. Research Contribution and Scope

This repository provides a reproducible research pipeline combining CAPM filtering, MFDCCA multifractal cross-correlation features, and TCN sequence modeling for cryptocurrency pairs trading, benchmarked against baseline and control variants out of sample. Current findings are experimental and do not establish superior trading performance.

---

## 11. Project Structure

```text
TCN-Pairs-Trading/
├── main_tcn.py        # Main experiment entry point
├── Result/            # Experiment outputs and logs
├── README.md          # Project documentation
└── ...                # CAPM, MFDCCA, TCN, and trading strategy modules
```

Exact module filenames may vary across repository versions.

---

## 12. Installation

Clone the repository and create a virtual environment:

```bash
git clone [https://github.com/AniLabThapa/TCN-Pairs-Trading.git](https://github.com/AniLabThapa/TCN-Pairs-Trading.git)
cd TCN-Pairs-Trading
python -m venv venv
```

Activate the virtual environment:

- **Windows (PowerShell):**

```powershell
venv\Scripts\activate
```

- **Linux / macOS:**

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 13. Running the Experiments

Execute the main experiment script:

```bash
python main_tcn.py
```

Verify configuration settings before running, including:
- Data source and date range
- Market proxy
- MFDCCA rolling window, moment orders $q$, and scales $s$
- TCN sequence length, channels, dilations, and training hyperparameters
- Validation and out-of-sample periods
- Pair-selection rules and transaction-cost assumptions

---

## 14. Reproducibility

To reproduce or audit experiment runs, record:
- Python and library versions (including random seeds)
- Data vendor, ticker definitions, and download/snapshot date
- CAPM estimation window, MFDCCA parameters, and TCN training setup
- Validation and out-of-sample split dates
- Fee, slippage, and execution assumptions

Historical market data feeds may be revised or restated over time, so exact metrics can vary across runs or environments.

---

## 15. Related Publication

This work builds on the CAPM-filtered MFDCCA pairs-trading framework presented in:

Thapa, A., & Cho, P. (2026). *A Multifractal Cross-Correlation Framework for Cryptocurrency Pair Trading with CAPM Filtering.* *Fractal and Fractional*, 10(8), 530. https://doi.org/10.3390/fractalfract10080530

---

## 16. Citation

```bibtex
@article{thapa2026multifractal,
  title={A Multifractal Cross-Correlation Framework for Cryptocurrency Pair Trading with CAPM Filtering},
  author={Thapa, Anil and Cho, Poongjin},
  journal={Fractal and Fractional},
  volume={10},
  number={8},
  pages={530},
  year={2026},
  doi={10.3390/fractalfract10080530}
}
```

---

## 17. Disclaimer

This code and documentation are provided strictly for academic research and educational purposes. Nothing in this repository constitutes financial, investment, or trading advice. Cryptocurrency markets are highly volatile, and backtested results do not guarantee future performance or account for real-world execution constraints such as slippage, liquidity limits, funding/borrowing costs, and exchange fees.
