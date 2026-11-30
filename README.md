
# TCN-Based Temporal Learning for Cryptocurrency Pairs Trading

A research implementation of a cryptocurrency pairs-trading framework combining **CAPM-based market filtering**, **Multifractal Detrended Cross-Correlation Analysis (MFDCCA)**, and a **Temporal Convolutional Network (TCN)**.

This project investigates whether deep learning can learn temporal patterns from multifractal cross-correlation features and use the learned representations to support cryptocurrency pair selection.

The framework extends an MFDCCA-based pairs-trading strategy by introducing a temporal-learning stage. Instead of relying only on the latest statistical features, the TCN receives a sequence of historical feature observations and learns patterns across time.

The project is designed for academic research and experimental evaluation. The current results do not establish that the TCN improves the baseline trading performance.

---

## 1. Research Objective

Pairs trading is a relative-value trading strategy that attempts to identify two assets whose prices or returns exhibit a sufficiently stable relationship.

When the relationship deviates from its estimated behavior, a trading strategy may take positions in the two assets with the expectation that the relationship will move back toward its historical pattern.

In this project, cryptocurrency pairs are analyzed using multifractal cross-correlation features calculated from market-filtered returns.

A Temporal Convolutional Network is then used to learn from the temporal evolution of these features.

The main research question is:

> Can a Temporal Convolutional Network learn useful temporal patterns from multifractal cross-correlation features and improve the selection of cryptocurrency pairs for trading?

The framework evaluates this question by comparing the baseline MFDCCA strategy with TCN-based selection experiments and control strategies.

---

## 2. Framework Overview

The framework consists of four main stages:

1. CAPM-based market filtering
2. MFDCCA feature extraction
3. TCN-based temporal learning
4. Pair selection and trading strategy evaluation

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

Each stage has a distinct purpose.

| Stage | Purpose |
|---|---|
| CAPM filtering | Reduce broad market-related return movements |
| MFDCCA | Extract cross-correlation and multifractal features |
| TCN | Learn temporal patterns from historical feature sequences |
| Pair selection | Use model outputs in the configured selection experiment |
| Backtesting | Evaluate strategy performance under the specified assumptions |

---

## 3. Mathematical Methodology

### 3.1 Price-to-Return Transformation

Let \(P_{i,t}\) denote the price of cryptocurrency \(i\) at time \(t\).

The logarithmic return is calculated as:

\[
r_{i,t}
=
\ln\left(\frac{P_{i,t}}{P_{i,t-1}}\right)
\]

where:

- \(P_{i,t}\) is the price of asset \(i\) at time \(t\)
- \(P_{i,t-1}\) is the previous price
- \(r_{i,t}\) is the log return

Log returns are used because they represent continuously compounded returns and are convenient for time-series analysis.

---

### 3.2 CAPM-Based Market Filtering

Cryptocurrency returns may contain a common market component caused by broad market movements.

To reduce this component, the framework applies a single-index market model based on CAPM.

For cryptocurrency \(i\):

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

The parameters are estimated using the selected historical estimation window.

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

The residual returns are used as inputs for MFDCCA.

#### Market proxy

The market proxy used in this implementation is the **S&P Cryptocurrency LargeCap Index**.

The purpose of this filtering stage is to reduce the influence of broad market movements before examining the cross-correlation structure between cryptocurrency pairs.

---

### 3.3 MFDCCA Feature Extraction

Multifractal Detrended Cross-Correlation Analysis (MFDCCA) is a statistical method used to investigate cross-correlations between two non-stationary time series across different temporal scales.

For a pair of cryptocurrencies \(i\) and \(j\), MFDCCA is applied to their CAPM-filtered residual return series:

\[
\epsilon_{i,t}
\quad \text{and} \quad
\epsilon_{j,t}
\]

The method examines whether the cross-correlation behavior changes with the scale of observation.

#### Step 1: Construct cumulative profiles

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

#### Step 2: Detrend each segment

Within each segment, a polynomial trend is fitted and removed.

The detrended profiles are used to calculate the local covariance between the two series.

#### Step 3: Calculate the q-order fluctuation function

The q-order fluctuation function is based on the average detrended covariance across segments.

Its scaling behavior is represented by:

\[
F_{xy}(q,s)
\propto
s^{h_{xy}(q)}
\]

where:

- \(q\) is the moment order
- \(s\) is the scale
- \(F_{xy}(q,s)\) is the q-order cross-fluctuation function
- \(h_{xy}(q)\) is the generalized cross-correlation scaling exponent

The exponent \(h_{xy}(q)\) describes how cross-fluctuations scale with the observation scale.

When the scaling exponent varies with \(q\), the cross-correlation structure may exhibit multifractal behavior.

#### Step 4: Extract multifractal features

The framework uses selected MFDCCA-derived features, including:

| Feature | Meaning |
|---|---|
| \(H\) | Selected generalized cross-correlation scaling exponent |
| \(\Delta H\) | Difference between selected generalized scaling exponents |
| \(\Delta \alpha\) | Width of the multifractal spectrum |

The generalized exponent \(h_{xy}(q)\) is related to the mass exponent through:

\[
\tau_{xy}(q)
=
q h_{xy}(q)-1
\]

The multifractal singularity strength is obtained through the Legendre transformation:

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

A wider spectrum indicates a broader range of scaling behavior across the selected moment orders.

The feature definitions and numerical estimation depend on the MFDCCA implementation and its configured moment orders and scales.

---

## 4. Deep Learning: What It Does in This Project

Deep learning is a machine-learning approach based on neural networks with learnable parameters.

A neural network transforms input data through a sequence of mathematical operations.

A general layer can be represented as:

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

The parameter update can be expressed generally as:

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

The gradient is calculated through backpropagation.

In this project, the neural network receives historical MFDCCA features rather than raw price data.

The purpose of deep learning is to learn temporal representations from the evolution of these statistical features.

---

## 5. Temporal Convolutional Network (TCN)

A Temporal Convolutional Network is a neural network architecture designed for sequential data.

Unlike a conventional fully connected network that treats input values primarily as a feature vector, a TCN applies convolutional filters along the time dimension.

This allows the model to learn patterns across consecutive observations.

The TCN used in this project is configured with temporal convolutional blocks, dilation settings, and residual connections.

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
- \(w_j\) are learnable convolution weights
- \(K\) is the kernel size
- \(y_t\) is the convolution output

The convolutional filter learns which combinations of historical observations are useful for the model.

For multiple input features and output channels, the operation is extended across feature and channel dimensions.

---

### 5.2 Causal Convolution

Causal convolution ensures that the output at time \(t\) depends only on current and previous observations.

It does not use future observations.

This is important in financial time-series modeling because a trading decision must not use information that was unavailable at the decision time.

A causal convolution can be written as:

\[
y_t
=
\sum_{j=0}^{K-1}
w_j x_{t-dj}
\]

where \(d\) is the dilation factor.

The indices refer only to time steps at or before \(t\).

---

### 5.3 Dilated Convolution

Dilated convolution expands the temporal spacing between filter elements.

For dilation \(d\):

\[
y_t
=
\sum_{j=0}^{K-1}
w_j x_{t-dj}
\]

When \(d=1\), the filter examines adjacent time steps.

When \(d=2\), the filter examines observations separated by two time steps.

When \(d=4\), the filter examines observations separated by four time steps.

The implementation uses the dilation configuration:

\[
d \in \{1,2,4\}
\]

This allows the network to examine temporal patterns at different distances.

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

For example, with kernel size \(K=3\) and dilation values \(1,2,4\):

\[
R
=
1
+
(3-1)(1+2+4)
\]

\[
R
=
1+14
=
15
\]

This is the receptive field for one convolution per dilation level.

If each temporal block contains multiple convolutional layers, the receptive field must account for every convolutional layer in the actual architecture.

The configured TCN input sequence in this project contains eight time steps. The model therefore receives a finite historical feature sequence, regardless of the theoretical receptive field of a deeper convolutional stack.

---

### 5.5 Residual Connections

Residual connections provide a shortcut path through a neural network block.

A residual block can be expressed as:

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

If the input and output dimensions differ, a projection may be used to match the dimensions.

Residual connections help preserve information and support gradient propagation during training.

---

## 6. TCN Input Representation

The TCN does not directly receive raw cryptocurrency prices.

It receives sequences of MFDCCA-derived features calculated from historical CAPM-filtered residual returns.

The configured input is:

\[
\mathbf{X}
\in
\mathbb{R}^{T\times F}
\]

where:

- \(T=8\) is the sequence length
- \(F=6\) is the number of input features

Therefore:

\[
\mathbf{X}
\in
\mathbb{R}^{8\times6}
\]

Conceptually, the input contains eight consecutive feature observations, each represented by six feature values.

The sequence is used to learn how the pair's statistical characteristics have evolved over time.

### Important distinction

The **MFDCCA rolling window** and the **TCN sequence length** are different parameters.

The MFDCCA rolling window determines how much return history is used to estimate each multifractal feature observation.

The TCN sequence length determines how many consecutive feature observations are provided to the neural network.

Thus, the TCN's eight time steps do not mean that MFDCCA is calculated using only eight days or eight return observations.

---

## 7. Why Combine MFDCCA and TCN?

MFDCCA and TCN have complementary roles.

MFDCCA provides statistical features describing the cross-correlation structure between two assets.

These features can capture scaling and multifractal characteristics that may not be visible from simple correlation alone.

However, one feature observation does not fully describe how the relationship has changed over time.

The TCN examines a sequence of feature observations and learns temporal patterns.

The combined framework separates the analysis into:

1. Statistical feature extraction
2. Temporal representation learning
3. Pair-selection experiments
4. Trading strategy evaluation

This design allows the project to investigate whether temporal learning adds information beyond the original statistical features.

---

## 8. Experimental Configuration

The current experiment configuration includes:

| Parameter | Configuration |
|---|---|
| Market | Cryptocurrency |
| Market proxy | S&P Cryptocurrency LargeCap Index |
| Number of cryptocurrencies | 20 |
| Statistical feature method | MFDCCA |
| Temporal model | TCN |
| TCN sequence length | 8 |
| Input feature dimension | 6 |
| TCN channels | 16 |
| Dilation settings | (1, 2, 4) |
| Validation period | 2022 |
| Out-of-sample period | 2023–2025 |
| Pair-selection experiments | TCN pooling and gating |
| Evaluation | Trading strategy backtest |

The validation period is used for model or threshold selection.

The out-of-sample period is used to evaluate the configured strategy.

All reported results should be interpreted in the context of the exact data, feature, training, and backtesting configuration.

---

## 9. Experimental Results

The following results are taken from the current experiment logs.

### 9.1 Sharpe Ratio Comparison

| Strategy | Sharpe Ratio |
|---|---:|
| Baseline MFDCCA | 1.0869 |
| TCN Pooling | -0.9204 |
| TCN Gate | 1.0869 |
| Random Pooling | -1.2742 |
| Gate All | 1.0869 |

### 9.2 Trading Activity

| Metric | Value |
|---|---:|
| Total weeks | 157 |
| Active weeks | 21 |
| Inactive weeks | 136 |
| Daily observations | 626 |

### 9.3 Interpretation

The current results do not demonstrate an improvement in Sharpe ratio from the TCN.

The TCN pooling experiment produced a negative Sharpe ratio.

The TCN gate matched the baseline MFDCCA result.

The gate-all control also matched the baseline, suggesting that the gate experiment did not alter the evaluated trading decisions in this configuration.

The random-pooling control performed worse than the baseline.

These results indicate that the current TCN configuration has not established a reliable performance advantage over the baseline MFDCCA strategy.

The results are reported transparently rather than presenting the TCN as a successful performance enhancement.

Further experiments would be needed to determine whether changes to the model architecture, training objective, feature representation, or pair-selection procedure can provide useful temporal information.

---

## 10. Research Contribution and Scope

This project investigates the integration of statistical multifractal features and temporal deep learning in a cryptocurrency pairs-trading framework.

The main methodological components are:

1. CAPM-based market filtering of cryptocurrency returns.
2. MFDCCA-based extraction of cross-correlation features.
3. Temporal learning from sequences of multifractal features using a TCN.
4. Comparison of baseline, TCN-based, and control strategies.
5. Out-of-sample evaluation of the resulting trading strategies.

The research contribution is the framework and experimental investigation of temporal learning on multifractal cross-correlation features.

The current results should not be interpreted as evidence that the TCN improves trading performance.

---

## 11. Project Structure

The repository contains the implementation of the trading framework, feature extraction, temporal model, and experiment outputs.

| Component | Purpose |
|---|---|
| `main_tcn.py` | Main TCN experiment entry point |
| CAPM modules | Market filtering and residual calculation |
| MFDCCA modules | Multifractal cross-correlation feature extraction |
| TCN modules | Temporal convolutional model |
| Trading strategy modules | Pair selection and strategy evaluation |
| `Result/` | Experiment outputs and result files |
| `README.md` | Project documentation |

File names may differ depending on the version of the repository.

---

## 12. Installation

Clone the repository:

```bash
git clone https://github.com/AniLabThapa/TCN-Pairs-Trading.git
cd TCN-Pairs-Trading
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
venv\Scripts\activate
```

Activate the environment on Linux or macOS:

```bash
source venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## 13. Running the Experiments

Run the main TCN experiment:

```bash
python main_tcn.py
```

The script executes the configured experiment and produces the corresponding outputs.

Before running the experiment, check the configuration for:

- Data source and date range
- Market proxy
- Rolling MFDCCA window
- TCN sequence length
- Validation and test periods
- Pair-selection parameters
- Transaction-cost assumptions

The numerical results depend on the experiment configuration and the data available at the time of execution.

---

## 14. Reproducibility

For reproducible experiments, record:

- Python version
- Package versions
- Random seeds
- Data source
- Data download date
- Training configuration
- Validation and test periods
- Transaction-cost assumptions

Financial data providers may revise historical data or change data availability. Exact numerical results may therefore vary if the data or environment changes.

---

## 15. Related Publication

The original MFDCCA-based pairs-trading framework is described in the following publication:

**Thapa, A., & Cho, P. (2026).**  
*A Multifractal Cross-Correlation Framework for Cryptocurrency Pair Trading with CAPM Filtering.*  
Fractal and Fractional, 10(8), 530.

DOI: https://doi.org/10.3390/fractalfract10080530

This repository extends the original framework by investigating temporal learning from multifractal cross-correlation features using a TCN.

---

## 16. Citation

If you use this repository in your research, please cite the related publication:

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

This repository is intended for academic research and educational purposes.

The experiments do not constitute financial advice or a recommendation to trade any cryptocurrency.

Historical backtesting results do not guarantee future performance. Cryptocurrency markets are volatile, and real-world trading may involve additional risks, slippage, liquidity constraints, exchange fees, and execution costs.
