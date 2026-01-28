import numpy as np
from scipy.stats import norm


class BlackScholes:
    """
    Implements the Black-Scholes model for calculating option prices and Greeks.

    This class provides a vectorized implementation of the Black-Scholes formulas,
    allowing for efficient computation over arrays of inputs.
    """

    @staticmethod
    def calc_greeks(S, K, T, r, sigma, option_type='call', q=0.0):
        """
        Calculates the Black-Scholes price and Greeks for a European option.

        Args:
            S (np.ndarray or float): Current stock price(s).
            K (np.ndarray or float): Option strike price(s).
            T (np.ndarray or float): Time to maturity in years.
            r (np.ndarray or float): Risk-free interest rate.
            sigma (np.ndarray or float): Volatility of the underlying asset.
            option_type (str): Type of the option, 'call' or 'put'.
            q (np.ndarray or float, optional): Annual dividend yield. Defaults to 0.0.

        Returns:
            dict: A dictionary containing the calculated price and greeks:
                  {'price', 'delta', 'gamma', 'theta', 'vega'}.
                  Returns a dictionary of NaNs if T=0 to avoid division by zero.
        """
        # Ensure inputs are numpy arrays for vectorization
        S, K, T, r, sigma, q = map(np.asanyarray, [S, K, T, r, sigma, q])

        # Handle the case where time to maturity is zero to avoid division by zero
        if np.any(T <= 1e-10):
            # For T=0, greeks are ill-defined or zero. Price is intrinsic value.
            if option_type == 'call':
                price = np.maximum(S - K, 0)
            else:  # put
                price = np.maximum(K - S, 0)

            # Return a dictionary of NaNs for greeks as they are not meaningful at expiry
            nan_vals = np.full_like(S, np.nan)
            return {
                'price': price,
                'delta': nan_vals,
                'gamma': nan_vals,
                'theta': nan_vals,
                'vega': nan_vals,
            }

        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        # Probability density function and cumulative distribution function
        n_d1 = norm.pdf(d1)
        N_d1 = norm.cdf(d1)
        N_d2 = norm.cdf(d2)

        # Vega is the same for calls and puts
        vega = S * np.exp(-q * T) * n_d1 * np.sqrt(T) / 100  # Per 1% change in vol

        # Gamma is the same for calls and puts
        gamma = np.exp(-q * T) * n_d1 / (S * sigma * np.sqrt(T))

        if option_type.lower() == 'call':
            price = S * np.exp(-q * T) * N_d1 - K * np.exp(-r * T) * N_d2
            delta = np.exp(-q * T) * N_d1
            theta = (- (S * sigma * np.exp(-q * T) * n_d1) / (2 * np.sqrt(T)) - r * K * np.exp(
                -r * T) * N_d2 + q * S * np.exp(-q * T) * N_d1) / 365
        elif option_type.lower() == 'put':
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
            delta = np.exp(-q * T) * (N_d1 - 1)
            theta = (- (S * sigma * np.exp(-q * T) * n_d1) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(
                -d2) - q * S * np.exp(-q * T) * norm.cdf(-d1)) / 365
        else:
            raise ValueError("Invalid option type. Choose 'call' or 'put'.")

        return {'price': price, 'delta': delta, 'gamma': gamma, 'theta': theta, 'vega': vega}

    @staticmethod
    def calc_implied_vol(target_price, S, K, T, r, option_type='call', q=0.0, tol=1e-5, max_iter=100):
        """
        Calculates the implied volatility of an option using Newton-Raphson method.

        Args:
            target_price (float): The market price of the option.
            S, K, T, r, q: Black-Scholes parameters.
            option_type (str): 'call' or 'put'.
            tol (float): Tolerance for convergence.
            max_iter (int): Maximum number of iterations.

        Returns:
            float: The implied volatility (sigma).
        """
        sigma = 0.5  # Initial guess
        for i in range(max_iter):
            greeks = BlackScholes.calc_greeks(S, K, T, r, sigma, option_type, q)
            price = greeks['price']
            vega = greeks['vega'] * 100 # Vega is per 1% change, convert to per 1.0 change

            diff = price - target_price
            if abs(diff) < tol:
                return sigma
            if vega < 1e-6: # Avoid division by zero for low vega
                return np.nan
            sigma = sigma - diff / vega
        return sigma # Return last guess if not converged