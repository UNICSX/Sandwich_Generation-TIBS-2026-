import os
import numpy as np
import joblib

# ============================
# Load Model & Scaler
# ============================

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "user_risk_model",
    "user_rf_model.pkl"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "user_risk_model",
    "user_scaler.pkl"
)

rf_model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


# ============================
# Risk Prediction Function
# ============================

def predict_user_risk(
    income,
    desired_savings,
    disposable_income,
    loan_repayment,
    insurance,
    dependents,
    total_expenses
):
    


# Input Validation

    if income <= 0:
        return "Conservative"

    if any(x < 0 for x in [
        desired_savings,
        disposable_income,
        # loan_repayment,
        # insurance,
        total_expenses
    ]):
        raise ValueError("Financial inputs cannot be negative.")

    if desired_savings > income:
        raise ValueError("Desired savings cannot exceed income.")

    if disposable_income > income:
        raise ValueError("Disposable income cannot exceed income.")

    if total_expenses > income:
        raise ValueError("Total expenses cannot exceed income.")

    if loan_repayment > income:
        raise ValueError("Loan repayment cannot exceed income.")
    """
    Takes simplified financial inputs and returns risk category.
    """

    # Avoid division by zero
    if income == 0:
        return "Conservative"

    # Compute ratios
    savings_ratio = desired_savings / income
    disposable_ratio = disposable_income / income
    debt_ratio = loan_repayment / income
    expense_ratio = total_expenses / income
    insurance_ratio = insurance / income

    features = np.array([[
        savings_ratio,
        disposable_ratio,
        debt_ratio,
        expense_ratio,
        insurance_ratio,
        dependents
    ]])

    # scale same way as training
    features_scaled = scaler.transform(features)

    prediction = rf_model.predict(features_scaled)[0]

    mapping = {
        0: "Conservative",
        1: "Moderate",
        2: "Aggressive"
    }

    return mapping[prediction]
