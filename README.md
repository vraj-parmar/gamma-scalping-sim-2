# Gamma Scalping Simulator (v2)

A comprehensive, Python-based simulation engine for backtesting, analyzing, and visualizing **Gamma Scalping** strategies. This project goes beyond simple backtesting by modeling realistic market microstructure (fees, slippage), implementing advanced volatility forecasting (GARCH), and using dynamic hedging bands (Whalley-Wilmott) to optimize execution.

It includes a **Streamlit dashboard** that provides a "Truth Teller" view—decomposing the portfolio's daily Profit & Loss (PnL) into its constituent Greek drivers (Delta, Gamma, Theta, Vega).

---

## 📂 Project Structure & File Guide

Here is a detailed breakdown of every file in the repository and its specific role in the simulation.

### 1. Root Directory

#### `backtest_main.py`
**The Orchestrator.** This is the entry point for the simulation.
*   **`generate_mock_data(days)`**: Creates synthetic market data (Geometric Brownian Motion for price, random walk for volatility). It generates daily Spot prices, Bid/Ask spreads, Implied Volatility (IV), and theoretical Option Greeks (Delta, Gamma, Theta, Vega).
*   **`run_backtest(...)`**: The main simulation loop.
    *   Iterates through the data day-by-day.
    *   Updates the **GARCH** model with the latest returns.
    *   Checks the **SmartGammaScalper** for entry/exit signals.
    *   Executes option trades (Straddles) via the **Portfolio**.
    *   Performs Delta Hedging using the **Whalley-Wilmott** logic.
    *   Calculates daily PnL attribution (The "Truth Teller").
    *   Saves results to `backtest_results.csv`.

#### `app.py`
**The Visualization Layer.** A Streamlit application to analyze the backtest results.
*   **Net Liquidation Value (NLV) Chart**: Plots the total portfolio value over time to show equity growth/drawdown.
*   **PnL Attribution Chart**: A stacked bar chart that breaks down *why* you made or lost money on a specific day.
    *   **Gamma PnL**: Profit from the stock moving (realized vol).
    *   **Theta PnL**: Loss from time decay (paying for the options).
    *   **Vega PnL**: Profit/Loss from changes in Implied Volatility.
    *   **Cost PnL**: Transaction fees and slippage.

### 2. `engine/` (Core Logic)

#### `engine/strategy.py`
**The Brains.** Contains the decision-making logic.
*   **`SmartGammaScalper` Class**:
    *   **`get_trade_signal_and_size(...)`**: Compares the GARCH forecast vs. Market IV.
        *   **Long Vol Regime**: If Forecast > Market IV (and IV Rank is low), it signals to BUY a straddle.
        *   **Short Vol Regime**: If Forecast < Market IV (and IV Rank is high), it signals to SELL a straddle.
        *   **Sizing**: Uses a "Kelly Lite" approach, scaling position size based on the magnitude of the "edge".
    *   **`get_hedge_action(...)`**: Determines if a hedge trade is needed based on the Whalley-Wilmott bands.
        *   **Long Vol Hedge**: "Buy Low, Sell High" (Scalping). Triggers when delta exceeds the band.
        *   **Short Vol Hedge**: "Stop Loss" logic. Triggers to limit risk when delta gets too large.

#### `engine/portfolio.py`
**The Accountant.** Manages cash, positions, and costs.
*   **`Portfolio` Class**:
    *   **`execute_stock_trade(...)`**: Simulates stock execution.
        *   **Maker vs. Taker**: Randomly assigns trades as "Passive" (earning a rebate) or "Aggressive" (paying a fee and slippage) based on `passive_fill_prob`.
    *   **`execute_option_trade(...)`**: Handles option entry/exit with per-contract fees.
    *   **`get_net_liquidation_value(...)`**: Calculates Mark-to-Market (MtM) value of cash + stock + options.
    *   **`get_sharpe_ratio(...)`**: Computes the risk-adjusted return metric.

### 3. `core/` (Math & Models)

#### `core/vol_forecast.py`
**The Crystal Ball.**
*   **`GarchForecaster` Class**: Wraps the `arch` library.
    *   **`fit_model(...)`**: Fits a **GARCH(1,1)** model to historical log returns.
    *   **`predict_next_day_vol()`**: Forecasts the annualized volatility for the next trading day. This forecast is the "Fair Value" volatility used to find edges in the market.

#### `core/whalley_wilmott.py`
**The Optimizer.**
*   **`calculate_optimal_bandwidth(...)`**: Implements the **Whalley-Wilmott** formula.
    *   Calculates the optimal delta deviation ($H$) allowed before hedging.
    *   **Formula**: $H = \left( \frac{3}{2} e^{-rT} \cdot \text{Cost} \cdot S \cdot \sigma^2 / |\gamma| \right)^{1/3}$
    *   **Intuition**: If transaction costs are high, the band widens (trade less). If volatility is high, the band widens (noise). If Gamma is high, the band narrows (risk is higher).

---

## 📊 Outputs & PnL Attribution

The simulation produces a `backtest_results.csv` file containing daily metrics. The most important feature is the **PnL Attribution**, which mathematically explains the source of returns.

| Column | Description |
| :--- | :--- |
| `nlv` | **Net Liquidation Value**. Total account equity. |
| `delta_pnl` | PnL from directional exposure (Stock + Option Delta). Ideally near zero for a hedged strategy. |
| `gamma_pnl` | **The Goal**. PnL from the convexity of the options. $\frac{1}{2} \Gamma (dS)^2$. Positive when long options and the market moves. |
| `theta_pnl` | **The Cost**. PnL from time decay. $\Theta \cdot dt$. Negative when long options. |
| `vega_pnl` | PnL from changes in Implied Volatility. $\nu \cdot d\sigma$. |
| `cost_pnl` | Negative PnL from commissions, fees, and bid-ask spread slippage. |
| `stock_pnl` | PnL specifically from the stock hedging instrument. |

**The "Truth Teller" Equation:**
$$ \text{Total PnL} \approx \text{Gamma PnL} + \text{Theta PnL} + \text{Vega PnL} + \text{Cost PnL} $$

*   If **Gamma PnL > |Theta PnL + Cost PnL|**, the strategy makes money (Realized Vol > Implied Vol).

---

## 🚀 How to Run

### 1. Setup Environment
Ensure you have Python 3.8+ and install the dependencies:
```bash
pip install pandas numpy streamlit plotly arch tqdm
```

### 2. Run the Simulation
Execute the backtest script. This generates the data, runs the strategy, and saves the CSV.
```bash
python backtest_main.py
```
*   *Look for the "Backtest Complete" message and the final Sharpe Ratio in the console.*

### 3. Analyze Results
Launch the dashboard to visualize the data.
```bash
streamlit run app.py
```
*   *A browser window will open. Use the "Daily PnL Components" chart to see if your Gamma PnL is covering your Theta bill.*

---

## ⚙️ Configuration Parameters

You can tweak these settings in `backtest_main.py` and `SmartGammaScalper` to test different hypotheses:

*   **`entry_threshold_vol`** (Default: 0.02): The minimum difference between Forecast Vol and Market IV to enter a trade. Higher = fewer, higher-conviction trades.
*   **`hedge_bandwidth_multiplier`** (Default: 1.0): Scales the Whalley-Wilmott band.
    *   `> 1.0`: Wider bands, fewer hedges, lower costs, higher risk.
    *   `< 1.0`: Tighter bands, more hedges, higher costs, lower risk.
*   **`passive_fill_prob`** (Default: 0.5): Probability of getting a "Maker" fill (rebate) vs. a "Taker" fill (fee + slippage).
*   **`cost_basis_bps`**: Transaction costs in basis points. Crucial for the Whalley-Wilmott calculation.

---

## ⚠️ Disclaimer

**Educational Use Only.** This simulator uses synthetic data (Geometric Brownian Motion) and theoretical pricing models (Black-Scholes approximations for Greeks). Real-world trading involves complexities not modeled here, such as discrete liquidity, market impact, and non-normal return distributions.
