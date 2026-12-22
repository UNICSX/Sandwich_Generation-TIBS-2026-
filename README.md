# WealthBridge: AI Portfolio Advisor for the Sandwich Generation

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://wealthbridge-tibs2026.streamlit.app/)

Research code for the TIBS 2026 paper.

The "sandwich generation" supports both ageing parents and children, so their savings, debts and dependents shape how much investment risk they can take. WealthBridge combines two models:

- an **LSTM** that forecasts the next-day NIFTY 50 return and turns it into a **market regime** (Bullish / Neutral / Bearish)
- a **Random Forest** that profiles an investor as **Conservative / Moderate / Aggressive** from their household finances

A fusion engine combines both into a personalised asset allocation and a shortlist of momentum stocks. Everything is shown in an interactive Streamlit dashboard.

## Live demo

**Try it in your browser, no installation needed: https://wealthbridge-tibs2026.streamlit.app/**

If the app has been idle, click **"Yes, get this app back up!"** and wait about a minute for it to start.

Enter a monthly financial profile in the sidebar. The risk profile, allocation and stock picks update instantly.

## Screenshots

**Market regime, investor risk profile, stock picks and portfolio allocation**

![WealthBridge dashboard overview](docs/screenshots/dashboard_overview.png)

**NIFTY 50 market performance over the last year**

![NIFTY 50 market performance chart](docs/screenshots/dashboard_charts.png)

## How it works

```
 Yahoo Finance prices (29 NIFTY stocks, NIFTY 50, SENSEX, 3 mutual funds; 2015 onwards)
        │
        ▼
 Daily return + 20-day volatility per asset  ──►  67 features
        │
        ▼
 LSTM (2 layers, 64 hidden, 30-day window)  ──►  next-day NIFTY 50 return
        │                                         > +0.2%  Bullish
        │                                         < −0.2%  Bearish
        │                                         else     Neutral
        ▼
 Fusion engine ◄── Random Forest risk profile ◄── savings, disposable income, loan,
        │                                          expenses, insurance (as ratios
        │                                          of income) + dependents
        ▼
 Asset allocation (Equity / Mutual Fund / Debt / Emergency Fund)
 + top momentum stocks (3 for Conservative, 5 otherwise)
```

**Allocation rule:** base equity is 40% (Conservative), 60% (Moderate) or 75% (Aggressive). It goes up 5 points in a Bullish regime and down 15 in a Bearish one, and is kept between 20% and 85%. The rest is split about 50 / 30 / 20 across mutual funds, debt and an emergency fund.

## Repository layout

| Path | Contents |
|---|---|
| `feature_engineering/` | Market data download, cleaning, and LSTM sequence preparation |
| `models/market_lstm_model/` | LSTM training script and trained weights (`market_model.pt`) |
| `models/user_risk_model/` | Random Forest training script, model and scaler |
| `inference/` | Market regime prediction, user risk prediction, momentum ranking, fusion engine |
| `dashboard/app.py` | Streamlit dashboard |
| `data/raw/` | Market price CSVs and the personal-finance dataset |
| `data/processed/` | Cleaned market features and the fitted scaler |
| `run_pipeline.py` | Runs the full training pipeline and then launches the dashboard |

## Run it locally

Requires Python 3.11 or newer.

```bash
pip install -r requirements.txt

# Launch the dashboard with the trained models included in the repo
streamlit run dashboard/app.py

# Or retrain everything from the raw data, then launch
python run_pipeline.py

# Skip training and just launch
python run_pipeline.py --skip-training
```

To refresh the market data, run `python download_market_data.py` from inside `feature_engineering/`, then rerun the pipeline.

## Data sources

- **Market data:** daily prices from [Yahoo Finance](https://finance.yahoo.com/) via the [`yfinance`](https://github.com/ranaroussi/yfinance) library. It is included here for reproducibility, and Yahoo Finance's terms of use apply.
- **Investor data:** `India_Personal_Finance.csv`, a public dataset of 20,000 Indian household budgets (income, expenses, savings, dependents) from Kaggle.

## Disclaimer

This is a research prototype for academic purposes. It is **not financial advice**.
