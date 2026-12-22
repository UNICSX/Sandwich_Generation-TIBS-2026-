import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# ============================
# Paths
# ============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models", "market_lstm_model")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "market_model.pt")


INPUT_SIZE = 67       # number of features
HIDDEN_SIZE = 64
NUM_LAYERS = 2
OUTPUT_SIZE = 1

BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

PATIENCE = 3          # Early stopping patience

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================
# Load data
# ============================
X = np.load(os.path.join(DATA_DIR, "X_lstm.npy"))
y = np.load(os.path.join(DATA_DIR, "y_lstm.npy"))

# Train-validation split (time-aware)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# ============================
# Dataset
# ============================
class MarketDataset(Dataset):
    def __init__(self, X, y): # Converts the arrays into pytorch tensors
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = MarketDataset(X_train, y_train)
val_dataset = MarketDataset(X_val, y_val)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# ============================
# LSTM Model
# ============================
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
        out = out[:, -1, :]      # Last timestep
        out = self.dropout(out)
        out = self.fc(out)
        return out.squeeze()

model = MarketLSTM().to(DEVICE)

# ============================
# Training setup
# ============================
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ============================
# Training loop with Early Stopping
# ============================
best_val_loss = float("inf")
patience_counter = 0

for epoch in range(EPOCHS):
    # ---- Training ----
    model.train()
    train_loss = 0.0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        optimizer.zero_grad()
        predictions = model(X_batch)
        loss = criterion(predictions, y_batch)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # Validation --> After each epoch , model will test it self in unseen data. 
    model.eval()
    val_loss = 0.0

    with torch.no_grad(): # tells the model not to learn anything from this ; only testing.
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            val_loss += loss.item()

    val_loss /= len(val_loader)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f}"
    )

    # ---- Early Stopping Logic ----
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), MODEL_PATH)
    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:
        print("⏹️ Early stopping triggered")
        break

print("\n Training complete")
print(f" Best model saved at: {MODEL_PATH}")
