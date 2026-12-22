import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf
import os
import sys
from datetime import datetime, timedelta

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from inference.predict_user_risk import predict_user_risk
from inference.market_inference import prediction, regime
from inference.recommend import top_5
from inference.fusion_engine import generate_final_recommendation

# =============================
# PAGE CONFIG
# =============================
st.set_page_config(
    page_title="WealthBridge ",
    layout="wide"
)


# STYLING 

st.markdown("""
<style>
body {
    background-color: #0E1117;
}
.block-container {
    padding-top: 2rem;
}
div[data-testid="metric-container"] {
    background-color: #1C1F26;
    padding: 15px;
    border-radius: 10px;
}
h1 {
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


# HEADER

st.title("WealthBridge ")
st.caption("AI-powered Market Intelligence & Personalized Allocation Engine")


# USER PROFILE

st.sidebar.header("Investor Financial Profile")

income = st.sidebar.number_input("Monthly Income", min_value=0.0, value=100000.0)
desired_savings = st.sidebar.number_input("Desired Monthly Savings", min_value=0.0, value=20000.0)
disposable_income = st.sidebar.number_input("Disposable Income", min_value=0.0, value=15000.0)
loan_repayment = st.sidebar.number_input("Loan Repayment", min_value=0.0, value=5000.0)
insurance = st.sidebar.number_input("Insurance Premium", min_value=0.0, value=3000.0)
dependents = st.sidebar.number_input("Number of Dependents", min_value=0, value=2)
total_expenses = st.sidebar.number_input("Total Monthly Expenses", min_value=0.0, value=50000.0)

# Predict risk automatically
try:
    user_risk = predict_user_risk(
        income=income,
        desired_savings=desired_savings,
        disposable_income=disposable_income,
        loan_repayment=loan_repayment,
        insurance=insurance,
        dependents=dependents,
        total_expenses=total_expenses
    )
except ValueError as e:
    st.sidebar.error(str(e))
    st.stop()

#Temporary
    # st.write("Predicted Risk:", user_risk)


# FINAL RECOMMENDATION

final_result = generate_final_recommendation(
    user_risk=user_risk,
    market_regime=regime,
    top_stocks=[s.replace("_return", "") for s in top_5.index]
)


# TOP SECTION

col1, col2, col3 = st.columns(3)

return_color = "#00C853" if prediction > 0 else "#D50000"

with col1:
    st.markdown(f"""
        <div style="
            padding:18px;
            border-radius:12px;
            background-color:#1C1F26;
            text-align:center;
        ">
        <div style="font-size:14px; color:gray;">Predicted NIFTY Return</div>
        <div style="font-size:24px; font-weight:600; color:{return_color};">
            {prediction:.4f}
        </div>
        </div>
    """, unsafe_allow_html=True)

# Dynamic Regime Color
if regime == "Bullish":
    regime_color = "#00C853"   # Green
elif regime == "Bearish":
    regime_color = "#D50000"   # Red
else:
    regime_color = "#FFD600"   # Yellow

with col2:
    st.markdown(f"""
        <div style="
            padding:18px;
            border-radius:12px;
            background-color:#1C1F26;
            text-align:center;
        ">
        <div style="font-size:14px; color:gray;">Market Regime</div>
        <div style="font-size:24px; font-weight:600; color:{regime_color};">
            {regime}
        </div>
        </div>
    """, unsafe_allow_html=True)


with col3:
    st.metric(
        label="Risk Profile",
        value=user_risk
    )

st.markdown("---")

# =============================
# STOCK PICKS
# =============================
st.subheader("Top Equity Picks")

stock_cols = st.columns(len(final_result["Selected Stocks"]))

for i, stock in enumerate(final_result["Selected Stocks"]):
    stock_cols[i].markdown(f"""
        <div style="
            padding:15px;
            border-radius:10px;
            background-color:#1C1F26;
            text-align:center;
        ">
        <b>{stock}</b>
        </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# =============================
# ALLOCATION
# =============================
st.subheader("Portfolio Allocation")

allocation_df = pd.DataFrame(
    list(final_result["Allocation"].items()),
    columns=["Asset Class", "Percentage"]
)

fig_alloc = go.Figure(
    data=[go.Pie(
        labels=allocation_df["Asset Class"],
        values=allocation_df["Percentage"],
        hole=0.5
    )]
)

fig_alloc.update_layout(
    height=400,
    showlegend=True,
    template="plotly_dark"
)

st.plotly_chart(fig_alloc, width="stretch")

st.markdown("---")

# =============================
# PERFORMANCE SECTION
# =============================
st.subheader("Market Performance (Last 1 Year)")

@st.cache_data(ttl=3600, show_spinner="Loading NIFTY 50 prices...")
def load_nifty_prices():
    """Fetch the last year of NIFTY 50 prices from Yahoo Finance.

    Yahoo often blocks requests from cloud servers, so if the download fails
    or comes back empty, fall back to the bundled data/raw/market/NSEI.csv.
    Returns (price_series, source_label).
    """
    end_date = datetime.today()
    start_date = end_date - timedelta(days=365)

    try:
        nifty = yf.download("^NSEI", start=start_date, end=end_date, progress=False)
        if isinstance(nifty.columns, pd.MultiIndex):
            nifty.columns = nifty.columns.get_level_values(0)
        price_column = "Adj Close" if "Adj Close" in nifty.columns else "Close"
        prices = nifty[price_column].dropna()
        if not prices.empty:
            return prices, "live (Yahoo Finance)"
    except Exception:
        pass

    # Fallback: saved CSV (rows 2-3 are Yahoo's 'Ticker' and 'Date' header rows)
    csv_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "data", "raw", "market", "NSEI.csv"
    )
    saved = pd.read_csv(csv_path, skiprows=[1, 2], index_col=0)
    saved.index = pd.to_datetime(saved.index, errors="coerce")
    saved = saved[saved.index.notna()]
    prices = pd.to_numeric(saved["Close"], errors="coerce").dropna()
    prices = prices[prices.index >= prices.index.max() - timedelta(days=365)]
    return prices, f"saved data up to {prices.index.max():%d %b %Y}"


nifty_prices, nifty_source = load_nifty_prices()

fig_perf = go.Figure()

fig_perf.add_trace(go.Scatter(
    x=nifty_prices.index,
    y=nifty_prices.values,
    mode="lines",
    name="NIFTY 50",
))


fig_perf.update_layout(
    template="plotly_dark",
    height=400,
    showlegend=True
)

st.plotly_chart(fig_perf, width="stretch")
st.caption(f"Source: {nifty_source}")

st.markdown("---")
st.caption("WealthBridge  • Hybrid Deep Learning Portfolio System")
