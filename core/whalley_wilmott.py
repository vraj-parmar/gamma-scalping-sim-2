import numpy as np


def calculate_optimal_bandwidth(gamma: float, spot_price: float, sigma: float,
                                trans_cost_percent: float, risk_free_rate: float, T: float) -> float:
    """
    Calculates the optimal delta hedging bandwidth (H) using the Whalley-Wilmott model.

    This model determines an optimal range (+/- H) around a delta-neutral position.
    Within this band, the cost of re-hedging outweighs the benefit of reducing risk.
    A hedge is only triggered when the portfolio's delta exceeds this bandwidth.

    The formula is:
    H = ( (3/2) * e^(-rT) * C * S * σ^2 / |γ| )^(1/3)
    where C is the proportional transaction cost.

    Reference:
    Whalley, A. E., & Wilmott, P. (1997). An asymptotic analysis of an optimal
    hedging strategy for option portfolios with transaction costs. Mathematical
    Finance, 7(3), 307-324.

    Args:
        gamma (float): The gamma of the option portfolio.
        spot_price (float): The current price of the underlying asset (S).
        sigma (float): The annualized volatility of the underlying asset (σ).
        trans_cost_percent (float): The proportional transaction cost as a percentage (e.g., 0.1 for 0.1%).
        risk_free_rate (float): The annualized risk-free interest rate (r).
        T (float): The time to expiration of the option in years.

    Returns:
        float: The optimal hedging bandwidth (H) in terms of delta (number of shares).
               Returns np.inf if gamma is near zero to prevent trading.
    """
    # Safety check: If gamma is negligible, delta is static, so no hedging is needed.
    # A near-zero gamma would cause a division-by-zero error.
    # Returning infinity creates a band so large it will never be breached.
    if abs(gamma) < 1e-9:
        return np.inf

    # Convert transaction cost from percentage to a proportional decimal
    cost_proportional = trans_cost_percent / 100.0

    # Implement the Whalley-Wilmott formula
    # We use the absolute value of gamma as it's a measure of curvature.
    numerator = 1.5 * np.exp(-risk_free_rate * T) * cost_proportional * spot_price * (sigma ** 2)
    bandwidth_cubed = numerator / abs(gamma)

    # Use np.cbrt for the cube root, which is equivalent to ** (1/3)
    optimal_H = np.cbrt(bandwidth_cubed)

    return optimal_H