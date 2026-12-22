import os
import pandas as pd
import numpy as np

# Base directory
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

RAW_MARKET_DIR = os.path.join(BASE_DIR, "data", "raw", "market")
PROCESSED_FILE = os.path.join(BASE_DIR, "data", "processed", "market_clean.csv")

def preprocess_single_asset(file_path):
    """
    Robust loader for Yahoo Finance CSVs.
    Handles:
    - Missing / index-based Date
    - Junk rows like 'Ticker'
    - String-based price columns (MF NAVs)
    """
    df = pd.read_csv(file_path)

    # Ensure Date column
    if "Date" not in df.columns:
        df.rename(columns={df.columns[0]: "Date"}, inplace=True)

    # Safe datetime parsing
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.sort_values("Date")

    # Choose price column
    price_col = "Adj Close" if "Adj Close" in df.columns else "Close"

# Done to remove  "Commas" from numeric values
    df[price_col] = (
        df[price_col]
        .astype(str)
        .str.replace(",", "", regex=False)
    )

    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")

    # Drop rows where price is missing or invalid
    df = df.dropna(subset=[price_col])

    # Compute features
    df["return"] = df[price_col].pct_change()
    df["volatility_20"] = df["return"].rolling(window=20).std()

    df = df[["Date", "return", "volatility_20"]]
    return df


def clean_and_merge_market_data():
    all_files = [f for f in os.listdir(RAW_MARKET_DIR) if f.endswith(".csv")]

    merged_df = None

    for file in all_files:
        file_path = os.path.join(RAW_MARKET_DIR, file)
        asset_name = file.replace(".csv", "")

        print(f"Processing {asset_name}")

        df_asset = preprocess_single_asset(file_path)

        # Rename columns to asset-specific
        df_asset = df_asset.rename(columns={
            "return": f"{asset_name}_return",
            "volatility_20": f"{asset_name}_volatility"
        })

        if merged_df is None:
            merged_df = df_asset
        else:
            merged_df = pd.merge(
                merged_df,
                df_asset,
                on="Date",
                how="outer"
            )

    # Sort by date
    merged_df = merged_df.sort_values("Date")

    # Handle missing values
    merged_df = merged_df.ffill().bfill()

    # Drop any remaining NaNs
    merged_df = merged_df.dropna()

    merged_df.to_csv(PROCESSED_FILE, index=False)
    print(f"\n Clean market dataset saved to:\n{PROCESSED_FILE}")
    print(f" Final shape: {merged_df.shape}")

if __name__ == "__main__":
    clean_and_merge_market_data()
