# TCN-Based Temporal Learning for Cryptocurrency Pairs Trading

A research project investigating whether a **Temporal Convolutional Network (TCN)** can learn temporal patterns from **multifractal cross-correlation features (MFDCCA)** to improve cryptocurrency pair selection—after removing broad market swings via **CAPM filtering**.

> **Research Note:** Academic research prototype. Out-of-sample tests (2023–2025) show that current TCN configurations do **not** beat the baseline MFDCCA strategy on Sharpe ratio, though TCN gating significantly reduces drawdown and trading turnover.

---

## 1. The Idea Behind This Project (In Plain English)

### What is Pairs Trading?
Imagine two cryptocurrencies that usually move together. When one suddenly surges or drops while the other lags behind, a **pairs-trading strategy** bets that the divergence is temporary—buying the lagging coin and shorting the leading coin until their relationship reverts toward normal.

### Why Combine CAPM, MFDCCA, and a TCN?
1. **Stripping Out Broad Market Noise (CAPM Filter):**  
   In crypto, almost every coin rises and falls together when Bitcoin or the overall market moves. Measuring correlation on raw prices makes nearly every pair look connected just because of market-wide swings. **CAPM filtering** removes the broad market component so we examine each coin's independent behavior.
2. **Measuring Complex Co-Movement (MFDCCA):**  
   Standard correlation only captures simple, linear relationships at one time scale. Crypto markets experience sharp crashes, volatility clustering, and different dynamics over short vs. long horizons. **MFDCCA** quantifies how two coins co-move across multiple time scales and market regimes.
3. **Learning From History Instead of One Snapshot (TCN):**  
   The baseline MFDCCA strategy selects pairs using only the *most recent* feature snapshot. This project asks: **Can a deep learning model (TCN) look across the last 8 feature snapshots to see how a pair's relationship is evolving before deciding whether to trade it?**

---

## 2. How the Pipeline Works

```text
Raw Crypto Prices (20 Coins)
         │
         ▼
1. Log Returns ──────────────────► Normalize price changes over time
         │
         ▼
2. CAPM Market Filter ───────────► Remove broad market trends (S&P Crypto LargeCap Index)
         │
         ▼
3. MFDCCA Feature Extraction ────► Measure multi-scale co-movement on residual returns
         │
         ▼
4. Sequence Builder (T=8, F=6) ──► Stack the last 8 feature snapshots per pair
         │
         ▼
5. Temporal ConvNet (TCN) ───────► Learn temporal patterns without future leakage
         │
         ▼
6. Pair Selection & Backtest ────► Evaluate TCN selection vs. baseline & control rules
```

---

## 3. Core Methodology & Equations

### 3.1 Log Returns
For asset $i$ at time $t$ with price $P_{i,t}$:

$$r_{i,t} = \ln\left(\frac{P_{i,t}}{P_{i,t-1}}\right)$$

### 3.2 CAPM Market Filtering
Each coin's return $r_{i,t}$ is regressed against the market proxy $r_{m,t}$ (**S&P Cryptocurrency LargeCap Index**) over a rolling window, keeping only the market-neutral residual $\epsilon_{i,t}$:

$$r_{i,t} = \alpha_i + \beta_i r_{m,t} + \epsilon_{i,t} \quad \Longrightarrow \quad \epsilon_{i,t} = r_{i,t} - \left(\hat{\alpha}_i + \hat{\beta}_i r_{m,t}\right)$$

### 3.3 MFDCCA Feature Extraction
For every pair $(i, j)$, MFDCCA analyzes their residual return series $\epsilon_{i,t}$ and $\epsilon_{j,t}$:

1. **Cumulative Profile:** Convert zero-mean residuals into a profile series:
   $$Y(k) = \sum_{t=1}^{k} \left(\epsilon_t - \bar{\epsilon}\right)$$
2. **Local Detrending:** Partition profiles into windows of scale $s$, remove a fitted polynomial trend in each window, and compute local cross-covariance.
3. **Fluctuation Scaling:** Compute the $q$-order cross-fluctuation function $F_{xy}(q, s)$ across moment orders $q$ and scales $s$:
   $$F_{xy}(q, s) \propto s^{h_{xy}(q)}$$
4. **Multifractal Spectrum:** Derive the mass exponent $\tau_{xy}(q)$, singularity strength $\alpha(q)$, and spectrum width $\Delta\alpha$:
   $$\tau_{xy}(q) = q h_{xy}(q) - 1, \qquad \alpha(q) = \frac{d\tau_{xy}(q)}{dq}, \qquad f(\alpha) = q\alpha - \tau_{xy}(q), \qquad \Delta\alpha = \alpha_{\max} - \alpha_{\min}$$

This yields **$F = 6$ statistical features** per pair (including generalized Hurst scaling exponents $H$, exponent spread $\Delta H$, and spectrum width $\Delta\alpha$).

### 3.4 Temporal Convolutional Network (TCN)
Rather than using a single observation, the model takes a sequence of **$T = 8$ consecutive feature snapshots** per pair:

$$\mathbf{X} \in \mathbb{R}^{8 \times 6}$$

*(Note: $T=8$ is the number of historical feature snapshots fed into the TCN; each individual snapshot is still estimated over the full MFDCCA rolling return window.)*

- **Causal Dilated 1D Convolutions:** Restricts predictions at time $t$ to current and past steps ($t - dj$) with dilations $d \in \{1, 2, 4\}$ across 16 channels, preventing look-ahead bias:
  $$y_t = \sum_{j=0}^{K-1} w_j x_{t - dj}$$
- **Receptive Field:** For kernel size $K$ and $L$ layers with dilations $d_1, \dots, d_L$:
  $$R = 1 + (K - 1)\sum_{l=1}^{L} d_l$$
- **Residual Connections:** Preserves signal flow across blocks:
  $$\mathbf{z} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$$

---

## 4. Key Findings (Out-of-Sample: 2023–2025)

Evaluated across **20 cryptocurrencies** (validation: **2022**; out-of-sample test: **2023–2025**, covering **157 weeks** with **21 active trading weeks** and **626 daily observations**):

| Strategy Role | Representative Model | Sharpe Ratio | Max Drawdown | Annualized Turnover |
| :--- | :--- | ---: | ---: | ---: |
| **Baseline (CAPM + MFDCCA)** | `ORIG_MFDCCA` | **1.09** | 11.31% | 1,161% |
| **Raw MFDCCA (No CAPM)** | `ORIG_MFDCCA_RAW` | 0.71 | 13.53% | 1,753% |
| **Classical Correlations** | `ORIG_PEARSON` / `COINTEGRATION` | -0.59 / -1.12 | 36.51% / 44.34% | ~2,070% |
| **TCN Direct Pair Selection** | `TCN_POOL` | -0.50 | 38.28% | 2,867% |
| **TCN Risk Gate Filter** | `TCN_GATE_FILTER` | 0.69 | **5.30%** | **600%** |

### What the Results Tell Us
1. **CAPM Filtering + MFDCCA Works Best:** Removing broad market movements lifts the MFDCCA Sharpe ratio from **0.71** to **1.09** (with a **58.3% win rate** and **1.97 profit factor**), clearly outperforming traditional Pearson correlation (-0.59) and cointegration (-1.12).
2. **Direct TCN Pair Ranking Underperforms:** Asking the TCN to directly select and pool pairs (`TCN_POOL`) yields a negative Sharpe (**-0.50**) and high turnover (**2,867%**), though it still beats random pair selection (**-1.02 Sharpe**).
3. **TCN Gating Acts as a Conservative Risk Filter:** Using the TCN to filter MFDCCA pairs (`TCN_GATE_FILTER`) cuts trading turnover nearly in half (**600%** vs. **1,161%**) and halves maximum drawdown (**5.30%** vs. **11.31%**), trading off some raw return (**11.51%** vs. **19.48%**) and Sharpe (**0.69** vs. **1.09**) for tighter downside protection.

---

## 5. Quick Start

```bash
# 1. Clone the repository
git clone [https://github.com/AniLabThapa/TCN-Pairs-Trading.git](https://github.com/AniLabThapa/TCN-Pairs-Trading.git)
cd TCN-Pairs-Trading

# 2. Create and activate a virtual environment
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate

# 3. Install dependencies and run
pip install -r requirements.txt
python main_tcn.py
```

### Repository Layout
```text
TCN-Pairs-Trading/
├── main_tcn.py        # Main experiment entry point
├── Result/            # Saved experiment logs and metrics
└── README.md          # Project documentation
```

---

## 6. Citation & Disclaimer

If you use this code or framework in your research, please cite the underlying paper:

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

> **Disclaimer:** This repository is for academic research and educational purposes only and does not constitute financial or trading advice. Backtested performance does not guarantee future results or account for all live trading costs (slippage, liquidity limits, funding fees, and exchange commissions).
