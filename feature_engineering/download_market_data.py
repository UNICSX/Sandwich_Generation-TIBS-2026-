import os
import yfinance as yf
from datetime import datetime
from market_tickers import STOCK_TICKERS, INDICES 

# Base project directory
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

RAW_MARKET_DIR = os.path.join(BASE_DIR, "data", "raw", "market")
os.makedirs(RAW_MARKET_DIR, exist_ok=True)

START_DATE = "2015-01-01"   # 10 years
END_DATE = datetime.today().strftime("%Y-%m-%d")

def download_and_save(ticker):
    print(f"📥 Downloading {ticker}")
    df = yf.download(
        ticker,
        start=START_DATE,
        end=END_DATE,
        progress=False
    )

    if df.empty:
        print(f"⚠️ No data found for {ticker}")
        return

    filename = ticker.replace("^", "").replace(".", "_") + ".csv"
    filepath = os.path.join(RAW_MARKET_DIR, filename)
    df.to_csv(filepath)
    print(f"✅ Saved: {filename}")

def main():
    print("\n=== Downloading STOCK DATA ===")
    for t in STOCK_TICKERS:
        download_and_save(t)

    print("\n=== Downloading MARKET INDICES ===")
    for idx in INDICES:
        download_and_save(idx)


    print("\n🎉 All market data downloaded successfully.")

if __name__ == "__main__":
    main()
