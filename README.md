# ₿ BTC MLP Strategy Monitor

> **Live Bitcoin trading strategy dashboard** — MLP Classifier + Monte Carlo Simulation,
> deployed on GitHub Pages with zero paid infrastructure.

![Pipeline](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=github-actions)
![Pages](https://img.shields.io/badge/Hosted-GitHub%20Pages-222?logo=github)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python)

---

## System Architecture

```
Binance API (OHLCV)
        │
        ▼
  strategy.py  ──── GitHub Actions (hourly cron) ────► data/results.json
  (MLP + MC)                                                  │
                                                              ▼
                                                   frontend/index.html
                                                   (GitHub Pages → browser)
```

No paid backend. The GitHub Actions runner *is* the server.

---

## Quick Start

### 1. Fork / clone this repository

```bash
git clone https://github.com/YOUR_USERNAME/btc-strategy.git
cd btc-strategy
```

### 2. Add Binance API secrets to GitHub

Go to **Settings → Secrets and Variables → Actions → New repository secret** and add:

| Secret name          | Value                        |
|----------------------|------------------------------|
| `BINANCE_API_KEY`    | Your Binance API key         |
| `BINANCE_API_SECRET` | Your Binance API secret      |

> **Note:** The strategy only uses public market-data endpoints (`GET /api/v3/klines`).
> Your keys need **no special permissions** — read-only is fine.
> You can even leave them blank and the script will still fetch public data.

### 3. Enable GitHub Pages

Go to **Settings → Pages** and set:

- **Source:** `GitHub Actions` (not "Deploy from a branch")

### 4. Trigger the first run

Go to **Actions → Run Strategy & Deploy → Run workflow** and click the green button.

After ~3–5 minutes your site will be live at:
```
https://YOUR_USERNAME.github.io/btc-strategy/
```

---

## Local Development

```bash
# Install deps
pip install -r requirements.txt

# Set env vars (or leave blank for public data)
export BINANCE_API_KEY=your_key
export BINANCE_API_SECRET=your_secret

# Run strategy — writes data/results.json
python strategy.py

# Serve frontend locally
cd frontend
python -m http.server 8080
# Visit http://localhost:8080
# The page fetches ../data/results.json (one level up)
```

---

## How it works

### Labeling Algorithm
Given a closing-price series smoothed by EMA(`backW`), a label is assigned
for each bar by looking `forW` bars ahead:

```
R = ((1 - f) × price[t+forW] − (1 + f) × price[t]) / price[t]

if a < |R| < b:
    Buy  if R > 0
    Sell if R < 0
else:
    Hold
```

Thresholds `a` (85th percentile) and `b` (99.7th percentile) are computed
from the open→close percentage change distribution.

### MLP Classifier
- Architecture: `(128, 64, 32)` hidden units, ReLU, Adam
- 23 engineered features: Bollinger Bands, RSI, Ultimate Oscillator,
  Z-Score, 4 EMAs, crossover signals, MACD
- **Random UnderSampler** balances the highly-skewed Hold-heavy dataset

### Monte Carlo
20 simulations (expandable) vary the thresholds `a` and `b` by ±1%
uniform noise, re-run the grid search, and record net profit per simulation.
The fan chart shows mean ± 1σ and ± 2σ bands.

### Grid Search
Exhaustive search over `backW ∈ {1,2,3}` and `forW ∈ {1,2,3}` (9 combos).
Best scheme = highest Buy-signal ratio among valid undersampled sets.

---

## File Structure

```
btc-strategy/
├── .github/
│   └── workflows/
│       └── main.yml          # CI/CD pipeline
├── data/
│   └── results.json          # auto-updated by GitHub Actions
├── frontend/
│   └── index.html            # single-page dashboard (no build step)
├── strategy.py               # main Python script
├── requirements.txt
└── README.md
```

---

## CV Talking Points

- **CI/CD pipeline** — GitHub Actions replaces a paid backend entirely
- **Data Engineering** — live OHLCV ingestion from Binance + 23 engineered features
- **ML deployment** — headless scikit-learn model writing structured JSON artifacts
- **Class imbalance** — Random UnderSampler on a 3-class (Buy/Sell/Hold) problem
- **Risk analytics** — Sharpe, Sortino, Max Drawdown, Win Rate
- **Monte Carlo** — probabilistic uncertainty quantification over strategy parameters
- **Zero-cost stack** — GitHub Actions (free tier) + GitHub Pages (free)
