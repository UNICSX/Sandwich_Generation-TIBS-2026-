import os
import pandas as pd
import numpy as np


# Paths

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "market_clean.csv")


# CONFIG

WINDOW_MOMENTUM = 20


# Load data

df = pd.read_csv(DATA_PATH)

# Identify stock return columns
stock_return_cols = [
    c for c in df.columns
    if "_return" in c
    and "NSEI" not in c
    and "BSESN" not in c
    and "0P" not in c
]


# Momentum Score

latest_window = df.tail(WINDOW_MOMENTUM)

momentum_scores = {}

for col in stock_return_cols:
    # simple cumulative return over last 20 days
    momentum_scores[col] = latest_window[col].sum()

# Convert to DataFrame
momentum_df = pd.DataFrame.from_dict(
    momentum_scores,
    orient="index",
    columns=["momentum"]
)

momentum_df = momentum_df.sort_values(
    by="momentum",
    ascending=False
)

# Top 5 stocks
top_5 = momentum_df.head(5)

# ============================
# Standalone demo (only when run directly: python -m inference.recommend)
# ============================
if __name__ == "__main__":
    from inference.market_inference import prediction, regime
    from inference.fusion_engine import generate_final_recommendation

    print(" WealthBridge Recommendation")
    print(f"\nMarket Regime: {regime}")
    print(f"Predicted NIFTY Return: {prediction:.6f}")

    print("\n🏆 Top 5 Momentum Stocks:")
    for stock in top_5.index:
        print(stock.replace("_return", ""))

    # Example user profile for the demo
    user_risk = "Aggressive"

    final_result = generate_final_recommendation(
        user_risk=user_risk,
        market_regime=regime,
        top_stocks=[s.replace("_return", "") for s in top_5.index]
    )

    print("\n🔵 Final WealthBridge Output:")
    print(final_result)
