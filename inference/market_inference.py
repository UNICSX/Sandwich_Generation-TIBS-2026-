import os
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import joblib


# Paths

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_PATH = os.path.join(BASE_DIR, "models", "market_lstm_model", "market_model.pt")


# Model Hyperparameters (must match training)

INPUT_SIZE = 67
HIDDEN_SIZE = 64
NUM_LAYERS = 2
OUTPUT_SIZE = 1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================
# Load scaler
# ============================
scaler = joblib.load(os.path.join(DATA_DIR, "market_scaler.pkl"))


# LSTM Model Definition

class MarketLSTM(nn.Module):
    def __init__(self):
        super(MarketLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.dropout(out)
        out = self.fc(out)
        return out.squeeze()


# Load model

model = MarketLSTM().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()


# Load latest data

df = pd.read_csv(os.path.join(DATA_DIR, "market_clean.csv"))

df_features = df.drop(columns=["Date"])

# Use last 30 rows
WINDOW_SIZE = 30
latest_window = df_features.iloc[-WINDOW_SIZE:]

# Separate target column
TARGET_COLUMN = "NSEI_return"
latest_X = latest_window.drop(columns=[TARGET_COLUMN]).values

# Scale
latest_X_scaled = scaler.transform(latest_X)

# Convert to tensor
latest_X_tensor = torch.tensor(latest_X_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)


# Predict

with torch.no_grad():
    prediction = model(latest_X_tensor).item()

print(f"\n Predicted next-day NIFTY return: {prediction:.6f}")


# Market Regime Logic

if prediction > 0.002:
    regime = "Bullish"
elif prediction < -0.002:
    regime = "Bearish"
else:
    regime = "Neutral"

print(f"📊 Market Regime: {regime}")
