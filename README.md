# TCN-Based Temporal Learning for Cryptocurrency Pairs Trading

A clean research implementation combining **CAPM market filtering**, **Multifractal Detrended Cross-Correlation Analysis (MFDCCA)**, and a **Temporal Convolutional Network (TCN)** for cryptocurrency pairs trading.

> **Note:** Academic research prototype. Current out-of-sample results do not show a Sharpe ratio improvement over the baseline MFDCCA strategy.

---

## Pipeline Overview

1. **Log Returns:** $r_{i,t} = \ln(P_{i,t} / P_{i,t-1})$
2. **CAPM Filtering:** Remove broad market co-movement using the **S&P Cryptocurrency LargeCap Index** ($r_{m,t}$):
   $$r_{i,t} = \alpha_i + \beta_i r_{m,t} + \epsilon_{i,t}, \qquad \epsilon_{i,t} = r_{i,t} - (\hat{\alpha}_i + \hat{\beta}_i r_{m,t})$$
3. **MFDCCA Features:** Build cumulative profiles $Y(k) = \sum_{t=1}^{k}(\epsilon_t - \bar{\epsilon})$, detrend segments of scale $s$, and estimate scaling exponents $h_{xy}(q)$ from $F_{xy}(q,s) \propto s^{h_{xy}(q)}$, along with $\tau_{xy}(q) = q h_{xy}(q) - 1$, $\alpha(q) = \frac{d\tau_{xy}(q)}{dq}$, $f(\alpha) = q\alpha - \tau_{xy}(q)$, and $\Delta\alpha = \alpha_{\max} - \alpha_{\min}$.
4. **TCN Temporal Learning:** Feed sequences $\mathbf{X} \in \mathbb{R}^{8 \times 6}$ ($T=8$ steps, $F=6$ features) through causal, dilated 1D convolutions ($d \in \{1, 2, 4\}$, 16 channels) with residual connections ($\mathbf{z} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$) and receptive field $R = 1 + (K-1)\sum_{l=1}^{L} d_l$.
5. **Pair Selection & Backtest:** Compare baseline, TCN pooling/gating, and control strategies across validation (**2022**) and out-of-sample (**2023–2025**) windows over 20 cryptocurrencies.

---

## Experimental Results (Out-of-Sample: 2023–2025)

| Strategy | Sharpe Ratio | Max Drawdown (%) | Profit Factor | Win Rate (%) | Annualized Turnover (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ORIG_BTC` | 1.3026 | 31.75 | 1.2742 | 51.15 | 0.00 |
| `ORIG_INDEX` | 0.8316 | 51.89 | 1.1691 | 53.66 | 0.00 |
| `ORIG_PEARSON` | -0.5855 | 36.51 | 0.8290 | 51.28 | 2118.25 |
| `ORIG_COINTEGRATION` | -1.1155 | 44.34 | 0.7083 | 47.22 | 2020.79 |
| `ORIG_DCCA` | -0.3346 | 26.18 | 0.9284 | 47.56 | 2129.34 |
| `ORIG_MFDCCA_RAW` | 0.7100 | 13.53 | 1.3909 | 54.05 | 1752.51 |
| `ORIG_MFDCCA` | **1.0869** | 11.31 | 1.9732 | **58.33** | 1161.11 |
| `TCN_POOL` | -0.4984 | 38.28 | 0.8797 | 48.56 | 2866.67 |
| `TCN_GATE_FILTER` | 0.6946 | **5.30** | **1.9815** | 57.50 | 600.00 |
| `TCN_STATIC_POOL` | 0.0000 | 0.00 | 0.0000 | 0.00 | 0.00 |
| `RANDOM_POOL_AVG` | -1.0190 | 70.17 | 0.8120 | 49.39 | 4898.33 |
| `THRESHOLD_GATE_ALL` | **1.0869** | 11.31 | 1.9732 | **58.33** | 1161.11 |

- **Trading Activity:** 157 total weeks (21 active, 136 inactive), 626 daily observations.
- **Takeaway:** `ORIG_MFDCCA` and `THRESHOLD_GATE_ALL` lead on Sharpe (`1.0869`); `TCN_GATE_FILTER` lowers max drawdown (`5.30%`) and turnover (`600%`) at a lower Sharpe (`0.6946`).

---

## Setup & Run

```bash
git clone [https://github.com/AniLabThapa/TCN-Pairs-Trading.git](https://github.com/AniLabThapa/TCN-Pairs-Trading.git)
cd TCN-Pairs-Trading
python -m venv venv
# Windows: venv\Scripts\activate | Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python main_tcn.py
```

---

## Citation & Disclaimer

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

For academic research and educational use only—not financial or trading advice.
