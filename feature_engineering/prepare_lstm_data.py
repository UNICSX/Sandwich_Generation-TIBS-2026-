import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib


# Paths

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "market_clean.csv")

OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# Parameters

WINDOW_SIZE = 30
TARGET_COLUMN = "NSEI_return" #NIFTY Return


# Load data

df = pd.read_csv(DATA_PATH)

# Drop Date column
df_features = df.drop(columns=["Date"])

# Separate target
y_raw = df_features[TARGET_COLUMN].values
X_raw = df_features.drop(columns=[TARGET_COLUMN]).values


# Normalize features

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

# Save scaler (important for inference)
joblib.dump(scaler, os.path.join(OUTPUT_DIR, "market_scaler.pkl"))


# Create sequences

X, y = [], []

for i in range(WINDOW_SIZE, len(X_scaled)):
    X.append(X_scaled[i - WINDOW_SIZE:i])
    y.append(y_raw[i])

X = np.array(X)
y = np.array(y)

print("✅ LSTM sequences created")
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")


# Save arrays

np.save(os.path.join(OUTPUT_DIR, "X_lstm.npy"), X)
np.save(os.path.join(OUTPUT_DIR, "y_lstm.npy"), y)

print("💾 Saved X_lstm.npy and y_lstm.npy")
