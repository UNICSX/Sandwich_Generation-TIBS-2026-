def get_allocation(user_risk, market_regime):
    
    # Base equity allocation by user type
    base_equity = {
        "Conservative": 40,
        "Moderate": 60,
        "Aggressive": 75
    }

    equity = base_equity[user_risk]

    # Adjust by market regime
    if market_regime == "Bullish":
        equity += 5
    elif market_regime == "Bearish":
        equity -= 15

    # Boundaries
    equity = max(20, min(equity, 85))

    # Remaining allocation
    remaining = 100 - equity

    mutual_fund = int(remaining * 0.5)
    debt = int(remaining * 0.3)
    # Emergency fund takes the rounding remainder so the total is always 100%
    emergency = remaining - mutual_fund - debt

    allocation = {
        "Equity %": equity,
        "Mutual Fund %": mutual_fund,
        "Debt %": debt,
        "Emergency Fund %": emergency
    }

    return allocation


def generate_final_recommendation(user_risk, market_regime, top_stocks):

    allocation = get_allocation(user_risk, market_regime)

    # Filter stocks for conservative users
    if user_risk == "Conservative":
        filtered_stocks = top_stocks[:3]
    else:
        filtered_stocks = top_stocks[:5]

    result = {
        "User Risk": user_risk,
        "Market Regime": market_regime,
        "Selected Stocks": filtered_stocks,
        "Allocation": allocation
    }

    return result
