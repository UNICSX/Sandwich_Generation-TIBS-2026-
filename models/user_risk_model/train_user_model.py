import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "user",
    "India_Personal_Finance.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models", "user_risk_model")
os.makedirs(MODEL_DIR, exist_ok=True)


df = pd.read_csv(DATA_PATH)


# Feature Engineering

df["Savings_Ratio"] = df["Desired_Savings"] / df["Income"]
df["Disposable_Ratio"] = df["Disposable_Income"] / df["Income"]
df["Debt_Ratio"] = df["Loan_Repayment"] / df["Income"]

expense_cols = [
    "Rent", "Groceries", "Transport", "Eating_Out",
    "Entertainment", "Utilities", "Healthcare",
    "Education", "Miscellaneous"
]

df["Total_Expenses"] = df[expense_cols].sum(axis=1)
df["Expense_Ratio"] = df["Total_Expenses"] / df["Income"]

df["Insurance_Ratio"] = df["Insurance"] / df["Income"]

risk_features = [
    "Savings_Ratio",
    "Disposable_Ratio",
    "Debt_Ratio",
    "Expense_Ratio",
    "Insurance_Ratio",
    "Dependents"
]

X = df[risk_features].copy() # All those columns are taken as input for the model

# Create Analytical Labels (Pseudo-labeling)


scaler = MinMaxScaler() # Converts the ratios between range of 0 and 1
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=risk_features)

X_scaled_df["Risk_Score"] = (
    0.30 * X_scaled_df["Savings_Ratio"] +
    0.25 * X_scaled_df["Disposable_Ratio"] -
    0.20 * X_scaled_df["Debt_Ratio"] -
    0.15 * X_scaled_df["Expense_Ratio"] +
    0.05 * X_scaled_df["Insurance_Ratio"] -
    0.05 * X_scaled_df["Dependents"]
)

X_scaled_df["Risk_Score"] = (
    (X_scaled_df["Risk_Score"] - X_scaled_df["Risk_Score"].min()) /
    (X_scaled_df["Risk_Score"].max() - X_scaled_df["Risk_Score"].min())
)

def classify(score):
    if score < 0.33:
        return 0   # Conservative
    elif score < 0.66:
        return 1   # Moderate
    else:
        return 2   # Aggressive

y = X_scaled_df["Risk_Score"].apply(classify)

print("\nLabel Distribution:")
print(y.value_counts())


# Train/Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled_df[risk_features], y, test_size=0.2, random_state=42
)


# Train Random Forest

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42
)

rf_model.fit(X_train, y_train)


# Evaluate

y_pred = rf_model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature Importance


importances = rf_model.feature_importances_

print("\nFeature Importance:")
for feature, importance in zip(risk_features, importances):
    print(f"{feature}: {importance:.4f}")

# Save Model & Scaler

joblib.dump(rf_model, os.path.join(MODEL_DIR, "user_rf_model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "user_scaler.pkl"))

print("\nRandom Forest Risk Model Saved Successfully.")
