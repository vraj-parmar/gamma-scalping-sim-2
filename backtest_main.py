import pandas as pd
import numpy as np
import warnings
from tqdm import tqdm

from engine.portfolio import Portfolio
from engine.strategy import SmartGammaScalper
from core.vol_forecast import GarchForecaster

# --- Mock Data Generation ---
# Suppress convergence warnings from the GARCH model during optimization
warnings.filterwarnings("ignore", category=UserWarning)

# In a real scenario, you would load this from a file (e.g., CSV, Parquet).
def generate_mock_data(days=500):
    """Generates mock market data for the simulation."""
    dates = pd.to_datetime(pd.date_range(start='2020-01-01', periods=days, freq='B'))
    # Simulate a random walk for price
    price_returns = np.random.normal(0, 0.015, days)
    prices = 100 * (1 + price_returns).cumprod()
    # Simulate some vol clustering
    vol_returns = np.random.normal(0, 0.05, days)
    vols = 0.20 * (1 + vol_returns).cumprod()
    vols = np.clip(vols, 0.10, 0.40)

    data = pd.DataFrame({
        'date': dates,
        'spot': prices,
        'bid': prices - 0.01,
        'ask': prices + 0.01,
        'iv': vols,
        # Mock Greeks for a hypothetical ATM straddle
        'call_price': np.full(days, 5.0),
        'put_price': np.full(days, 4.5),
        'delta': np.full(days, 0.05), # Net delta of straddle
        'gamma': np.full(days, 0.15),
        'theta': np.full(days, -0.08),
        'vega': np.full(days, 0.40)
    }).set_index('date')
    data['log_returns'] = np.log(data['spot'] / data['spot'].shift(1))
    return data


def run_backtest(market_data: pd.DataFrame,
                 entry_threshold_vol: float = 0.02,
                 hedge_bandwidth_multiplier: float = 1.0) -> tuple[float, float]:
    """
    Main function to run the gamma scalping backtest with PnL attribution.

    Args:
        market_data (pd.DataFrame): The market data to run the backtest on.
        entry_threshold_vol (float): The "edge" required to open a position.
        hedge_bandwidth_multiplier (float): A multiplier for the Whalley-Wilmott band.

    Returns:
        A tuple containing (Final NLV, Sharpe Ratio).
    """
    # 1. --- Initialization ---
    portfolio = Portfolio(
        initial_cash=100_000,
        passive_fill_prob=0.5,
        fee_structure={'maker_fee_per_share': -0.0002, 'taker_fee_per_share': 0.0007, 'option_fee_per_contract': 0.65}
    )
    strategy = SmartGammaScalper(
        entry_threshold_vol=entry_threshold_vol,
        exit_threshold_vol=0.0,
        base_position_size=10,
        max_position_size=20
    )
    vol_forecaster = GarchForecaster()

    results = []
    position_open = False
    position_greeks = {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0}

    # 2. --- Main Simulation Loop ---
    # We start from day 252 to ensure we have enough data for the first GARCH fit.
    for i in range(252, len(market_data)):
        today = market_data.index[i]
        prev_day = market_data.index[i-1]

        today_data = market_data.iloc[i]
        prev_data = market_data.iloc[i-1]

        # --- PnL Attribution Calculation (The Truth Teller) ---
        # Calculated based on the state of the portfolio *before* today's trading.
        spot_change = today_data['spot'] - prev_data['spot']
        iv_change = today_data['iv'] - prev_data['iv']
        time_elapsed_years = 1 / 252.0

        # Calculate PnL from the option position's Greek exposure
        delta_pnl = position_greeks['delta'] * spot_change
        gamma_pnl = 0.5 * position_greeks['gamma'] * (spot_change ** 2)
        theta_pnl = position_greeks['theta'] * time_elapsed_years * 100 # Theta is often per day, we scale to match option value
        vega_pnl = position_greeks['vega'] * iv_change * 100 # Vega is per 1% change, we scale to match option value

        # Calculate PnL from the stock hedging position
        stock_pnl = portfolio.stock_shares * spot_change

        # --- Strategy & Execution Logic ---
        # A. Fit the GARCH model on a rolling window (e.g., past year)
        returns_history = market_data['log_returns'].iloc[i-252:i]
        vol_forecaster.fit_model(returns_history)
        garch_forecast = vol_forecaster.predict_next_day_vol()

        # B. Check for entry/exit signals
        entry_signal, size = strategy.get_trade_signal_and_size(garch_forecast, today_data['iv'])

        # C. Execute trades based on signals
        start_of_day_fees = portfolio.total_fees_paid

        if not position_open and entry_signal:
            # Open a new straddle position
            portfolio.execute_option_trade(today, size, today_data['call_price'], 'call')
            portfolio.execute_option_trade(today, size, today_data['put_price'], 'put')
            position_open = True
            # Store the greeks of the newly opened position
            position_greeks = {
                'delta': today_data['delta'] * size * 100,
                'gamma': today_data['gamma'] * size * 100,
                'theta': today_data['theta'] * size,
                'vega': today_data['vega'] * size
            }

        elif position_open and not entry_signal:
            # Close the position (simplified: just reset state)
            position_open = False
            position_greeks = {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0}
            # In a real sim, you'd execute closing trades for options

        # D. Delta Hedging Logic using Whalley-Wilmott
        if position_open:
            # Calculate the optimal hedging bandwidth
            H = strategy.calculate_whalley_wilmott_band(
                gamma=position_greeks['gamma'],
                spot_price=today_data['spot'],
                sigma=today_data['iv'],
                T=1/252.0, # Time to expiry (simplified as 1 day)
                risk_free_rate=0.0
            )
            # Apply the user-defined multiplier
            H_adjusted = H * hedge_bandwidth_multiplier

            # Check if a hedge is needed
            current_portfolio_delta = position_greeks['delta'] + portfolio.stock_shares
            trade_quantity = strategy.get_hedge_action(current_portfolio_delta, H_adjusted)
            if abs(trade_quantity) > 0: # Execute any non-zero hedge
                portfolio.execute_stock_trade(today, trade_quantity, today_data['bid'], today_data['ask'])

        # --- End of Day Accounting ---
        end_of_day_fees = portfolio.total_fees_paid
        cost_pnl = -(end_of_day_fees - start_of_day_fees) # Costs are a negative PnL

        # Update portfolio NLV
        portfolio.update_options_value(today_data['call_price'] * size if position_open else 0,
                                       today_data['put_price'] * size if position_open else 0)
        nlv = portfolio.get_net_liquidation_value(today_data['spot'])
        portfolio.log_daily_nlv(today_data['spot'])
        # Store results
        results.append({
            'date': today,
            'nlv': nlv,
            'garch_forecast': garch_forecast,
            'market_iv': today_data['iv'],
            'position_open': position_open,
            'delta_pnl': delta_pnl,
            'gamma_pnl': gamma_pnl,
            'theta_pnl': theta_pnl,
            'vega_pnl': vega_pnl,
            'stock_pnl': stock_pnl,
            'cost_pnl': cost_pnl
        })

    results_df = pd.DataFrame(results).set_index('date')
    final_nlv = results_df['nlv'].iloc[-1]
    sharpe_ratio = portfolio.get_sharpe_ratio()

    return final_nlv, sharpe_ratio

if __name__ == '__main__':
    # Generate data once
    full_market_data = generate_mock_data(days=365 * 3)
    # Run a single backtest with default parameters
    final_nlv, sharpe = run_backtest(full_market_data, entry_threshold_vol=0.02, hedge_bandwidth_multiplier=1.0)
    print("Backtest Complete.")
    print(f"Final NLV: ${final_nlv:,.2f}")
    print(f"Sharpe Ratio: {sharpe:.2f}")
    # Save results for the app to use
    # final_results.to_csv("backtest_results.csv") # This is now handled within the optimization script