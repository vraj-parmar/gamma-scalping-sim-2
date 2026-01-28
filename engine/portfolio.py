import pandas as pd
import numpy as np
import random


class Portfolio:
    """
    Manages the financial state of a trading portfolio, including cash,
    positions, and transaction costs like fees and slippage.
    """

    def __init__(self, initial_cash: float = 100_000.0, fee_structure: dict = None, passive_fill_prob: float = 0.5):
        """
        Initializes the portfolio with starting cash and cost parameters.

        Args:
            initial_cash (float): The starting cash balance.
            fee_structure (dict): A dictionary defining the cost structure.
                                  Example: {'maker_fee': -0.0002, 'taker_fee': 0.0007, 'option_fee_per_contract': 0.65}
            passive_fill_prob (float): The probability (0.0 to 1.0) of a limit order getting a passive "maker" fill.
        """
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.stock_shares = 0
        self.options_value = 0.0  # Mark-to-market value of the options position
        self.passive_fill_prob = passive_fill_prob

        # Default fee structure if none is provided
        if fee_structure is None:
            self.fee_structure = {
                'maker_fee_per_share': -0.0002,  # Example rebate
                'taker_fee_per_share': 0.0007,   # Example fee
                'option_fee_per_contract': 0.65
            }
        else:
            self.fee_structure = fee_structure

        # PnL Tracking
        # Gross PnL is tracked implicitly by changes in NLV before costs.
        # Net PnL is tracked by the final NLV after costs are deducted from cash.
        self.total_fees_paid = 0.0
        self.total_slippage_paid = 0.0
        self.trade_log = []
        self.nlv_history = [initial_cash]

    def execute_stock_trade(self, timestamp: pd.Timestamp, quantity: int, bid_price: float, ask_price: float):
        """
        Executes a stock trade, simulating passive vs. aggressive fills.

        Args:
            timestamp (pd.Timestamp): The time of the trade.
            quantity (int): The number of shares to trade. Positive for a buy, negative for a sell.
            bid_price (float): The best bid price at the time of the trade.
            ask_price (float): The best ask price at the time of the trade.
        """
        is_buy = quantity > 0
        trade_type = 'Maker'
        slippage_cost = 0.0

        # Simulate if the passive limit order gets filled or if we need to be aggressive
        if random.random() < self.passive_fill_prob:
            # --- Passive Fill (Maker) ---
            # Filled at the mid-price, receives a maker fee/rebate.
            exec_price = (bid_price + ask_price) / 2.0
            commission = abs(quantity) * self.fee_structure.get('maker_fee_per_share', 0.0)
            trade_type = 'Maker'
        else:
            # --- Aggressive Fill (Taker) ---
            # Crosses the spread to get filled, pays a taker fee.
            exec_price = ask_price if is_buy else bid_price
            commission = abs(quantity) * self.fee_structure.get('taker_fee_per_share', 0.0)
            trade_type = 'Taker'
            # Slippage is the cost incurred by crossing the spread vs. mid-price
            mid_price = (bid_price + ask_price) / 2.0
            slippage_cost = abs(quantity) * abs(exec_price - mid_price)

        trade_value = quantity * exec_price
        total_cost = commission + slippage_cost

        # Update portfolio state
        self.stock_shares += quantity
        # For maker rebates (negative commission), this correctly increases cash
        self.cash -= (trade_value + commission)
        self.total_fees_paid += commission
        self.total_slippage_paid += slippage_cost

        # Log the trade for later analysis
        self.trade_log.append({
            'timestamp': timestamp,
            'asset': 'stock',
            'type': trade_type,
            'quantity': quantity,
            'price': exec_price,
            'trade_value': trade_value,
            'slippage_cost': slippage_cost,
            'transaction_fee': commission
        })

    def execute_option_trade(self, timestamp: pd.Timestamp, quantity: int, price: float, option_type: str):
        """
        Executes an option trade, updating cash and logging the transaction.
        Assumes a simple fixed fee per option contract trade.

        Args:
            timestamp (pd.Timestamp): The time of the trade.
            quantity (int): The number of contracts. Positive for buy, negative for sell.
            price (float): The price per contract.
            option_type (str): 'call' or 'put'.
        """
        trade_value = quantity * price * 100  # Standard option multiplier
        # For options, the fee is often per contract
        fee = self.fee_structure.get('option_fee_per_contract', 1.00) * abs(quantity)

        self.cash -= (trade_value + fee)
        self.total_fees_paid += fee

        self.trade_log.append({
            'timestamp': timestamp,
            'asset': f'option_{option_type}',
            'quantity': quantity,
            'price': price,
            'trade_value': trade_value,
            'transaction_fee': fee
        })

    def update_options_value(self, call_price: float, put_price: float):
        """
        Updates the mark-to-market value of the straddle being held.
        This assumes the portfolio is holding one long straddle (1 call + 1 put).

        Args:
            call_price (float): The current market price of the call option.
            put_price (float): The current market price of the put option.
        """
        self.options_value = call_price + put_price

    def get_net_liquidation_value(self, current_stock_price: float) -> float:
        """
        Calculates the total current value of the portfolio if all positions were closed.

        Args:
            current_stock_price (float): The current market price of the underlying stock.

        Returns:
            float: The total net value of the portfolio.
        """
        stock_position_value = self.stock_shares * current_stock_price
        nlv = self.cash + self.options_value + stock_position_value
        return nlv

    def log_daily_nlv(self, current_stock_price: float):
        """
        Calculates and logs the current Net Liquidation Value for performance tracking.
        Should be called once at the end of each trading day.
        """
        nlv = self.get_net_liquidation_value(current_stock_price)
        self.nlv_history.append(nlv)

    def get_trade_log_df(self) -> pd.DataFrame:
        """
        Returns the trade log as a pandas DataFrame.

        Returns:
            pd.DataFrame: A DataFrame containing the history of all executed trades.
                          Returns an empty DataFrame if no trades have been made.
        """
        if not self.trade_log:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.trade_log)
        df.set_index('timestamp', inplace=True)
        return df

    def get_sharpe_ratio(self, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
        """
        Calculates the annualized Sharpe Ratio of the strategy's returns.

        Args:
            risk_free_rate (float): The annualized risk-free rate.
            periods_per_year (int): The number of trading periods in a year (e.g., 252 for days).

        Returns:
            float: The annualized Sharpe Ratio. Returns 0 if not enough data.
        """
        if len(self.nlv_history) < 2:
            return 0.0

        nlv_series = pd.Series(self.nlv_history)
        daily_returns = nlv_series.pct_change().dropna()

        if daily_returns.std() == 0:
            return 0.0

        excess_returns = daily_returns - (risk_free_rate / periods_per_year)
        sharpe_ratio = excess_returns.mean() / excess_returns.std()
        annualized_sharpe = sharpe_ratio * np.sqrt(periods_per_year)

        return annualized_sharpe