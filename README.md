
# TCN-Based Temporal Learning for Cryptocurrency Pairs Trading

A research project investigating whether a **Temporal Convolutional Network (TCN)** can learn temporal patterns from **multifractal cross-correlation features (MFDCCA)** to improve cryptocurrency pair selection after removing broad market movements through **CAPM-based market filtering**.

This framework combines statistical feature extraction with temporal deep learning. MFDCCA characterizes the cross-correlation structure between cryptocurrency pairs, while the TCN learns from the historical evolution of these features.

> **Research Note:** This is an academic research prototype. The reported out-of-sample experiments (2023–2025) show that direct TCN-based pair selection does not outperform the baseline MFDCCA strategy in Sharpe ratio. However, the TCN risk-gating configuration reduces maximum drawdown and trading turnover, indicating a potential role as a conservative risk filter rather than a return-maximizing pair-selection model.

---

## 1. Research Motivation

### What Is Pairs Trading?

Pairs trading is a relative-value trading strategy that identifies two assets whose prices or returns exhibit a historical relationship.

When the relationship deviates from its usual behavior, the strategy may take opposite positions in the two assets:

- Buy the relatively underperforming asset.
- Short the relatively outperforming asset.
- Close the positions when the relationship moves back toward its expected behavior.

The objective is to profit from relative price movements rather than relying entirely on the direction of the overall market.

### Why Combine CAPM, MFDCCA, and TCN?

The framework combines three methods, each serving a different purpose.

**1. CAPM-Based Market Filtering**

Cryptocurrency returns often contain a strong common market component. When the overall crypto market rises or falls, many assets move together.

Measuring pair relationships directly from raw returns may therefore identify common market exposure rather than an asset-specific relationship.

CAPM-based filtering estimates and removes the component associated with a broad cryptocurrency market proxy. The remaining residual returns are used for pair analysis.

**2. Multifractal Cross-Correlation Analysis**

Traditional Pearson correlation measures linear association and does not describe how cross-correlation changes across temporal scales.

Cryptocurrency markets exhibit volatility clustering, abrupt market movements, and changing dependence structures.

MFDCCA examines cross-correlation scaling behavior across multiple scales and provides statistical features describing the relationship between two residual return series.

**3. Temporal Convolutional Network**

The baseline MFDCCA strategy uses the latest available feature snapshot to evaluate candidate pairs.

This project investigates whether a TCN can learn from the evolution of these features over time.

Instead of considering only one observation, the TCN receives the most recent eight consecutive feature snapshots and learns temporal patterns that may indicate changes in the pair relationship.

The central research question is:

> Can temporal learning from multifractal cross-correlation features provide useful information for cryptocurrency pair selection or risk filtering?

---

## 2. Research Pipeline

```text
Cryptocurrency Price Data
          |
          v
     Log Returns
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
       (T = 8, F = 6)
          |
          v
 Temporal Convolutional Network
          |
          v
 TCN-Based Pair Selection
     or Risk Gating
          |
          v
 Trading Strategy Backtesting
          |
          v
 Out-of-Sample Evaluation
```

| Stage | Purpose |
|---|---|
| Log returns | Represent relative price changes |
| CAPM filtering | Reduce broad market-related return movements |
| MFDCCA | Extract multifractal cross-correlation features |
| Sequence construction | Organize historical feature observations |
| TCN | Learn temporal patterns from feature sequences |
| Pair selection / gating | Apply model outputs to trading decisions |
| Backtesting | Evaluate return, risk, and trading activity |

---

## 3. Mathematical Methodology

### 3.1 Log Returns

Let \(P_{i,t}\) denote the price of cryptocurrency \(i\) at time \(t\).

The logarithmic return is:

\[
r_{i,t}
=
\ln\left(\frac{P_{i,t}}{P_{i,t-1}}\right)
\]

where:

- \(P_{i,t}\) is the price of asset \(i\) at time \(t\)
- \(P_{i,t-1}\) is the previous price
- \(r_{i,t}\) is the log return

Log returns provide a convenient representation of price changes for financial time-series analysis.

---

### 3.2 CAPM-Based Market Filtering

For each cryptocurrency, the return is modeled using a single-index market model:

\[
r_{i,t}
=
\alpha_i
+
\beta_i r_{m,t}
+
\epsilon_{i,t}
\]

where:

- \(r_{i,t}\) is the return of cryptocurrency \(i\)
- \(r_{m,t}\) is the market proxy return
- \(\alpha_i\) is the asset-specific intercept
- \(\beta_i\) is the market sensitivity
- \(\epsilon_{i,t}\) is the residual return

The model is estimated over a rolling historical window.

The residual return is calculated as:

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

The residual series represents the return component not explained by the fitted market model.

These residual returns are used as inputs to MFDCCA.

**Market proxy:** S&P Cryptocurrency LargeCap Index.

The purpose of this stage is to reduce broad market-related movements before analyzing the cross-correlation structure between cryptocurrency pairs.

---

### 3.3 MFDCCA Feature Extraction

Multifractal Detrended Cross-Correlation Analysis (MFDCCA) is a statistical method for investigating cross-correlations between two non-stationary time series across multiple temporal scales.

For a cryptocurrency pair \((i,j)\), MFDCCA is applied to the CAPM-filtered residual return series:

\[
\epsilon_{i,t}
\quad \text{and} \quad
\epsilon_{j,t}
\]

The method examines how the cross-correlation structure changes with the observation scale and moment order.

#### Step 1: Construct the cumulative profile

For a residual return series \(\epsilon_t\), the cumulative profile is:

\[
Y(k)
=
\sum_{t=1}^{k}
\left(
\epsilon_t-\bar{\epsilon}
\right)
\]

where:

- \(Y(k)\) is the cumulative profile
- \(\bar{\epsilon}\) is the mean residual return
- \(k\) is the time index

The profiles are divided into segments of length \(s\).

#### Step 2: Local detrending

Within each segment, a polynomial trend is fitted and removed.

The detrended profiles are used to calculate local covariance between the two series.

This step reduces the influence of local trends when estimating cross-correlation scaling behavior.

#### Step 3: q-order fluctuation function

The q-order cross-fluctuation function is calculated across selected moment orders \(q\) and scales \(s\).

Its scaling behavior is represented by:

\[
F_{xy}(q,s)
\propto
s^{h_{xy}(q)}
\]

where:

- \(F_{xy}(q,s)\) is the q-order cross-fluctuation function
- \(q\) is the moment order
- \(s\) is the temporal scale
- \(h_{xy}(q)\) is the generalized cross-correlation scaling exponent

The scaling exponent describes how cross-fluctuations change with the observation scale.

When the scaling exponent varies with \(q\), the cross-correlation structure may exhibit multifractal behavior.

#### Step 4: Multifractal spectrum

The generalized scaling exponent is used to obtain the mass exponent:

\[
\tau_{xy}(q)
=
q h_{xy}(q)-1
\]

The singularity strength is obtained through the Legendre transformation:

\[
\alpha(q)
=
\frac{d\tau_{xy}(q)}{dq}
\]

The multifractal spectrum is:

\[
f(\alpha)
=
q\alpha-\tau_{xy}(q)
\]

The spectrum width is:

\[
\Delta\alpha
=
\alpha_{\max}-\alpha_{\min}
\]

The spectrum width summarizes the range of estimated singularity strengths.

#### MFDCCA Features

The framework uses six statistical feature values per pair and time step.

The feature set includes multifractal characteristics such as:

- Generalized Hurst scaling information \(H\)
- Scaling-exponent differences \(\Delta H\)
- Multifractal spectrum width \(\Delta\alpha\)
- Additional feature values defined by the implementation

The exact feature construction is determined by the feature-extraction code.

---

## 4. Deep Learning and Temporal Learning

### 4.1 What Is Deep Learning?

Deep learning is a machine-learning approach that uses neural networks with learnable parameters.

A neural network transforms input data through a sequence of mathematical operations.

A general neural-network layer can be expressed as:

\[
\mathbf{h}^{(l)}
=
\sigma
\left(
\mathbf{W}^{(l)}
\mathbf{h}^{(l-1)}
+
\mathbf{b}^{(l)}
\right)
\]

where:

- \(\mathbf{h}^{(l-1)}\) is the input to layer \(l\)
- \(\mathbf{W}^{(l)}\) is the learnable weight matrix
- \(\mathbf{b}^{(l)}\) is the bias vector
- \(\sigma\) is a nonlinear activation function
- \(\mathbf{h}^{(l)}\) is the layer output

During training, the model learns its parameters by minimizing a loss function.

A general optimization update is:

\[
\theta_{k+1}
=
\theta_k
-
\eta
\nabla_{\theta}
\mathcal{L}(\theta_k)
\]

where:

- \(\theta\) represents model parameters
- \(\eta\) is the learning rate
- \(\mathcal{L}\) is the training loss
- \(\nabla_{\theta}\mathcal{L}\) is the gradient of the loss

The gradient is calculated using backpropagation.

In this project, deep learning is used to learn temporal representations from historical MFDCCA features rather than directly from raw prices.

---

## 5. Temporal Convolutional Network (TCN)

A Temporal Convolutional Network is a neural-network architecture designed for sequential data.

TCNs apply convolutional filters along the time dimension. These filters learn patterns from historical observations while preserving their chronological order.

The TCN in this project uses:

- Causal temporal convolutions
- Dilated convolutions
- Residual connections
- Multiple convolutional channels

### 5.1 Temporal Convolution

A one-dimensional temporal convolution can be represented as:

\[
y_t
=
\sum_{j=0}^{K-1}
w_j x_{t-j}
\]

where:

- \(x_t\) is the input at time \(t\)
- \(w_j\) are learnable filter weights
- \(K\) is the kernel size
- \(y_t\) is the convolution output

The convolutional filter learns which combinations of historical observations are useful for the model.

---

### 5.2 Causal Convolution

Causal convolution ensures that the output at time \(t\) depends only on current and previous observations.

It does not use future observations.

A causal dilated convolution can be written as:

\[
y_t
=
\sum_{j=0}^{K-1}
w_j x_{t-dj}
\]

where \(d\) is the dilation factor.

The input indices refer only to time steps at or before \(t\).

This structure is important for financial time-series modeling because a trading decision must not use information that was unavailable at the decision time.

---

### 5.3 Dilated Convolution

Dilated convolution expands the spacing between filter elements.

The implementation uses dilation settings:

\[
d \in \{1,2,4\}
\]

These dilation levels allow the model to examine temporal relationships at different distances.

For example:

- \(d=1\): examines adjacent time steps
- \(d=2\): examines observations separated by two time steps
- \(d=4\): examines observations separated by four time steps

Dilated convolution expands the temporal context without requiring a very deep network.

---

### 5.4 Receptive Field

The receptive field is the number of input time steps that can influence a particular output.

For a stack of convolutional layers with kernel size \(K\) and dilation values \(d_1,d_2,\ldots,d_L\), the receptive field is:

\[
R
=
1
+
(K-1)
\sum_{l=1}^{L}d_l
\]

For example, with kernel size \(K=3\) and dilation values \(1,2,4\), assuming one convolution per dilation level:

\[
R
=
1+(3-1)(1+2+4)
\]

\[
R
=
1+14
=
15
\]

If each temporal block contains multiple convolutional layers, the receptive field must account for every convolutional layer in the actual architecture.

The configured input sequence in this project contains eight historical feature observations.

---

### 5.5 Residual Connections

Residual connections provide a shortcut path through a neural-network block.

A residual block can be represented as:

\[
\mathbf{z}
=
\mathcal{F}(\mathbf{x})
+
\mathbf{x}
\]

where:

- \(\mathbf{x}\) is the block input
- \(\mathcal{F}(\mathbf{x})\) is the learned transformation
- \(\mathbf{z}\) is the block output

If input and output dimensions differ, a projection can be used to match their dimensions.

Residual connections help preserve information and support gradient propagation during training.

---

## 6. TCN Input Representation

The TCN does not directly receive raw cryptocurrency prices.

It receives sequences of MFDCCA-derived features calculated from historical CAPM-filtered residual returns.

The input representation is:

\[
\mathbf{X}
\in
\mathbb{R}^{T\times F}
\]

where:

- \(T=8\) is the sequence length
- \(F=6\) is the feature dimension

Therefore:

\[
\mathbf{X}
\in
\mathbb{R}^{8\times6}
\]

Each row represents one historical feature observation, and each column represents one feature.

The TCN learns from the evolution of these feature values over time.

> **Important:** The TCN sequence length and the MFDCCA rolling window are different parameters. The MFDCCA rolling window determines how much return history is used to estimate each feature snapshot. The TCN sequence length determines how many consecutive feature snapshots are supplied to the neural network.

---

## 7. TCN Pair Selection and Risk Gating

The project evaluates two main ways of using the TCN output.

### TCN Direct Pair Selection

The model is used to rank or select candidate pairs based on the learned temporal representation.

This experiment investigates whether temporal feature learning can identify pairs with stronger trading potential than the baseline selection method.

### TCN Risk Gate

The TCN is used as a filter for the baseline MFDCCA strategy.

Instead of replacing the original pair-selection method, the gate determines whether a baseline trading signal should be allowed.

This approach investigates whether temporal learning can help reduce risk or trading activity while preserving the baseline strategy's statistical selection process.

The gating experiment is therefore evaluated as a risk-filtering approach, not only as a return-prediction model.

---

## 8. Experimental Configuration

| Parameter | Configuration |
|---|---|
| Market | Cryptocurrency |
| Market proxy | S&P Cryptocurrency LargeCap Index |
| Number of cryptocurrencies | 20 |
| Feature extraction | MFDCCA |
| Temporal model | TCN |
| Input sequence length | 8 |
| Input feature dimension | 6 |
| TCN channels | 16 |
| Dilation settings | (1, 2, 4) |
| Validation period | 2022 |
| Out-of-sample period | 2023–2025 |
| Evaluation | Pair selection and risk gating |

The validation period is used for model and threshold selection.

The out-of-sample period is used to evaluate the configured trading strategies.

---

## 9. Out-of-Sample Results (2023–2025)

The reported evaluation covers 20 cryptocurrencies, with 2022 used for validation and 2023–2025 used for out-of-sample testing.

The evaluation contains 157 weeks, 21 active trading weeks, and 626 daily observations.

### 9.1 Strategy Comparison

| Strategy | Representative Model | Sharpe Ratio | Max Drawdown | Annualized Turnover |
|---|---|---:|---:|---:|
| Baseline CAPM + MFDCCA | `ORIG_MFDCCA` | **1.09** | 11.31% | 1,161% |
| Raw MFDCCA (No CAPM) | `ORIG_MFDCCA_RAW` | 0.71 | 13.53% | 1,753% |
| Pearson Correlation | `ORIG_PEARSON` | -0.59 | 36.51% | ~2,070% |
| Cointegration | `COINTEGRATION` | -1.12 | 44.34% | ~2,070% |
| TCN Direct Pair Selection | `TCN_POOL` | -0.50 | 38.28% | 2,867% |
| TCN Risk Gate Filter | `TCN_GATE_FILTER` | 0.69 | **5.30%** | **600%** |

### 9.2 Main Findings

**1. CAPM Filtering Improves the MFDCCA Baseline**

The baseline CAPM-filtered MFDCCA strategy achieves a Sharpe ratio of 1.09, compared with 0.71 for raw MFDCCA without CAPM filtering.

The filtered baseline also reports lower maximum drawdown and lower annualized turnover.

This result supports the importance of reducing broad market-related movements before analyzing pair relationships in this experiment.

**2. Direct TCN Pair Selection Underperforms**

The `TCN_POOL` configuration produces a negative Sharpe ratio of -0.50 and high annualized turnover.

Although it performs better than the reported random-pooling control, direct TCN pair selection does not outperform the baseline MFDCCA strategy.

This suggests that learning temporal patterns from the current feature representation is not sufficient to produce a stronger pair-ranking strategy in the evaluated configuration.

**3. TCN Gating Provides a More Conservative Risk Profile**

The `TCN_GATE_FILTER` configuration reduces annualized turnover from 1,161% to 600%.

It also reduces maximum drawdown from 11.31% to 5.30%.

However, the Sharpe ratio decreases from 1.09 to 0.69, and the reported return decreases from 19.48% to 11.51%.

The TCN gate therefore trades some return and Sharpe performance for lower drawdown and reduced trading activity.

This result suggests that the TCN may be more useful as a conservative risk filter than as a direct pair-selection model in the current experiment.

### 9.3 Summary

The results indicate that:

- CAPM filtering improves the baseline MFDCCA strategy in the reported experiment.
- Direct TCN pair selection does not outperform the baseline.
- TCN gating reduces drawdown and turnover.
- The risk reduction comes with lower return and Sharpe ratio.

The current results do not establish that the TCN improves overall risk-adjusted performance. They demonstrate a trade-off between return generation and risk control.

---

## 10. Research Contribution

This project investigates the integration of statistical multifractal features and temporal deep learning in a cryptocurrency pairs-trading framework.

The main methodological components are:

1. CAPM-based filtering of broad market-related return movements.
2. MFDCCA-based extraction of cross-correlation and multifractal features.
3. Temporal learning from sequences of multifractal features using a TCN.
4. Evaluation of TCN-based direct pair selection.
5. Evaluation of TCN gating as a risk-filtering mechanism.
6. Comparison against baseline and control strategies using out-of-sample data.

The contribution is the experimental framework and investigation of temporal learning on multifractal cross-correlation features.

The findings suggest that temporal learning may have a different role in trading-system design: rather than replacing statistical pair selection, it may be useful for filtering trading activity and controlling downside risk.

---

## 11. Quick Start

### Clone the Repository

```bash
git clone https://github.com/AniLabThapa/TCN-Pairs-Trading.git
cd TCN-Pairs-Trading
```

### Create a Virtual Environment

```bash
python -m venv venv
```

### Activate the Environment

Windows PowerShell:

```powershell
venv\Scripts\activate
```

Linux or macOS:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Main Experiment

```bash
python main_tcn.py
```

Before running, check the configuration for the data source, date range, rolling MFDCCA window, TCN sequence length, validation and test periods, pair-selection settings, and transaction-cost assumptions.

---

## 12. Repository Structure

```text
TCN-Pairs-Trading/
├── main_tcn.py
├── Result/
├── requirements.txt
└── README.md
```

The repository also contains the implementation modules for CAPM filtering, MFDCCA feature extraction, TCN modeling, pair selection, and strategy evaluation.

The exact file structure may vary with the repository version.

---

## 13. Reproducibility

For reproducible experiments, record:

- Python version
- Package versions
- Random seeds
- Data source and download date
- Feature-extraction configuration
- Model architecture and training parameters
- Validation and test periods
- Pair-selection thresholds
- Transaction-cost assumptions

Financial data providers may revise historical data or change data availability. Results may therefore vary if the data or software environment changes.

---

## 14. Related Publication

The original MFDCCA-based pairs-trading framework is described in:

**Thapa, A., & Cho, P. (2026).**  
*A Multifractal Cross-Correlation Framework for Cryptocurrency Pair Trading with CAPM Filtering.*  
Fractal and Fractional, 10(8), 530.

https://doi.org/10.3390/fractalfract10080530

This repository extends the original framework by investigating temporal learning from multifractal cross-correlation features using a TCN.

---

## 15. Citation

If you use the underlying framework in your research, please cite the related publication:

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

## 16. Disclaimer

This repository is intended for academic research and educational purposes only.

The experiments do not constitute financial advice or a recommendation to trade any cryptocurrency.

Historical backtesting results do not guarantee future performance. Cryptocurrency markets are volatile, and real-world trading may involve additional risks, including slippage, liquidity constraints, funding fees, exchange commissions, and execution limitations.
