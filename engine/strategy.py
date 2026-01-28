from core.whalley_wilmott import calculate_optimal_bandwidth
from enum import Enum


class GammaScalper:
    """
    Implements the core logic for a gamma scalping (delta hedging) strategy.

    This class determines when to hedge a portfolio based on its delta and
    provides a method to approximate intraday changes in delta.
    """

    def __init__(self, hedge_threshold_delta: float = 5.0):
        """
        Initializes the strategy with a delta threshold for hedging.

        Args:
            hedge_threshold_delta (float): The absolute delta value at which a
                                           hedge trade is triggered. This represents
                                           the total delta of the portfolio (e.g.,
                                           the delta of 100 SPY shares).
        """
        self.hedge_threshold_delta = hedge_threshold_delta

    def check_signal(self, current_portfolio_delta: float) -> float:
        """
        Determines if a hedge trade is needed based on the current portfolio delta.

        Args:
            current_portfolio_delta (float): The current delta of the entire portfolio.

        Returns:
            float: The number of shares to trade to neutralize delta.
                   - A positive value indicates a BUY order.
                   - A negative value indicates a SELL order.
                   - Returns 0.0 if no trade is needed (delta is within the threshold).
        """
        if abs(current_portfolio_delta) > self.hedge_threshold_delta:
            # To neutralize delta, we take the opposite position in the underlying.
            # If portfolio delta is +7, we need to sell 7 shares (returns -7).
            # If portfolio delta is -7, we need to buy 7 shares (returns +7).
            trade_quantity = -current_portfolio_delta
            return trade_quantity
        else:
            return 0.0

    @staticmethod
    def estimate_intraday_delta(eod_delta: float, eod_gamma: float,
                                current_stock_price: float, eod_stock_price: float) -> float:
        """
        Approximates the current delta of an option position using EOD greeks.

        This is a Taylor expansion approximation: Delta_t ≈ Delta_t-1 + Gamma * dS,
        where dS is the change in the underlying's price.

        Args:
            eod_delta (float): The delta of the position at the end of the previous day.
            eod_gamma (float): The gamma of the position at the end of the previous day.
            current_stock_price (float): The current real-time price of the underlying.
            eod_stock_price (float): The closing price of the underlying from the previous day.

        Returns:
            float: The estimated current delta of the options position.
        """
        price_change = current_stock_price - eod_stock_price
        estimated_delta = eod_delta + (eod_gamma * price_change)
        return estimated_delta


class TradingRegime(Enum):
    """Defines the volatility trading regime."""
    FLAT = 0         # No position
    LONG_VOL = 1     # Buying options (Long Gamma)
    SHORT_VOL = -1   # Selling options (Short Gamma)


class SmartGammaScalper:
    """
    Implements an advanced gamma scalping strategy using dynamic hedging bands
    from the Whalley-Wilmott model and a regime filter for trade entry.
    """

    def __init__(self,
                 cost_basis_bps: float = 1.0,
                 entry_threshold_vol: float = 0.02,
                 exit_threshold_vol: float = 0.0,
                 base_position_size: float = 10.0,
                 kelly_scaling_factor: float = 0.1,
                 max_position_size: float = 20.0,
                 iv_rank_short_threshold: float = 80.0,
                 iv_rank_long_threshold: float = 20.0):
        """
        Initializes the smart strategy with transaction cost parameters.

        Args:
            cost_basis_bps (float): The round-trip transaction cost expressed
                                    in basis points (1 bps = 0.01%).
            entry_threshold_vol (float): The minimum "edge" (forecast_vol - market_iv)
                                         required to open a position (e.g., 0.02 for 2%).
            exit_threshold_vol (float): The "edge" level below which an open
                                        position should be closed (e.g., 0.0 for 0%).
            base_position_size (float): The standard size of a position to take.
            kelly_scaling_factor (float): A factor to scale the "edge" for position sizing.
                                          Represents a simplified "volatility of volatility".
            max_position_size (float): The maximum allowed position size (e.g., 20 contracts).
        """
        # Convert basis points to a percentage for the Whalley-Wilmott model
        self.trans_cost_percent = cost_basis_bps / 10000.0
        self.entry_threshold_vol = entry_threshold_vol
        self.exit_threshold_vol = exit_threshold_vol
        self.base_position_size = base_position_size
        self.kelly_scaling_factor = kelly_scaling_factor
        self.max_position_size = max_position_size
        self.iv_rank_short_threshold = iv_rank_short_threshold
        self.iv_rank_long_threshold = iv_rank_long_threshold

    def get_trade_signal_and_size(self,
                                  garch_vol_forecast: float,
                                  current_market_iv: float,
                                  iv_percentile: float) -> tuple[TradingRegime, float]:
        """
        Generates a trade signal and position size based on the volatility "edge".

        The "edge" is the difference between our GARCH forecast and the market's
        implied volatility. A positive edge suggests IV is underpriced.

        This version implements a regime switch:
        - IV Rank > 80: Look to sell volatility (Short Straddle).
        - IV Rank < 20: Look to buy volatility (Long Straddle).

        Args:
            garch_vol_forecast (float): The GARCH model's prediction for future volatility.
            current_market_iv (float): The current implied volatility from the market.
            iv_percentile (float): The current IV's rank over a lookback period (e.g., 6 months).

        Returns:
            A tuple containing:
            - TradingRegime: The determined trading mode (LONG_VOL, SHORT_VOL, or FLAT).
            - float: The calculated position size. Returns 0 if no entry signal.
        """
        edge = garch_vol_forecast - current_market_iv

        # Regime B: High IV -> Sell Volatility
        if iv_percentile > self.iv_rank_short_threshold and edge < -self.entry_threshold_vol:
            # Edge is negative (IV is overpriced), and IV is in a high percentile.
            # "Kelly Lite" sizing: scale size by the magnitude of the edge.
            size = self.base_position_size * (abs(edge) / self.kelly_scaling_factor)
            # Clamp the position size and apply 50% risk reduction for short vol.
            final_size = min(size, self.max_position_size) * 0.5
            return TradingRegime.SHORT_VOL, final_size

        # Regime A: Low IV -> Buy Volatility
        elif iv_percentile < self.iv_rank_long_threshold and edge > self.entry_threshold_vol:
            # Edge is positive (IV is underpriced), and IV is in a low percentile.
            # "Kelly Lite" sizing: scale size by the magnitude of the edge.
            size = self.base_position_size * (edge / self.kelly_scaling_factor)
            # Clamp the position size to the defined max
            final_size = min(size, self.max_position_size)
            return TradingRegime.LONG_VOL, final_size

        # Default case: Stay flat if conditions aren't met or if edge signals an exit.
        # Note: A more complex model could handle exits separately.
        return TradingRegime.FLAT, 0.0

    def get_target_delta(self, current_price: float, sma_50: float) -> float:
        """
        Determines the target delta based on a simple trend-following rule.
        This introduces a directional bias to the hedging strategy.

        Args:
            current_price (float): The current spot price of the underlying.
            sma_50 (float): The 50-period simple moving average of the price.

        Returns:
            float: The target delta for the portfolio.
                   - Returns a positive delta for an uptrend (Price > SMA).
                   - Returns a negative delta for a downtrend (Price < SMA).
        """
        # These target deltas are simplified. In a real system, they might be
        # scaled by trend strength or volatility.
        # For this implementation, we use a fixed value.
        if current_price > sma_50:
            return 0.15  # Positive delta bias in an uptrend
        else:
            return -0.15  # Negative delta bias in a downtrend

    def calculate_whalley_wilmott_band(self, gamma: float, spot_price: float, sigma: float, T: float, risk_free_rate: float) -> float:
        """Helper to expose the bandwidth calculation."""
        return calculate_optimal_bandwidth(
            gamma=gamma,
            spot_price=spot_price,
            sigma=sigma,
            trans_cost_percent=self.trans_cost_percent,
            risk_free_rate=risk_free_rate,
            T=T
        )

    def get_hedge_action(self, current_delta: float, target_delta: float, H: float, regime: TradingRegime) -> float:
        """
        Calculates the optimal hedge trade based on the Whalley-Wilmott bandwidth.
 
        The logic is inverted for SHORT_VOL regimes (reverse scalping).

        Args:
            current_delta (float): The current delta of the entire portfolio.
            target_delta (float): The desired delta for the portfolio (e.g., from a trend model).
            H (float): The pre-calculated optimal hedging bandwidth.
            regime (TradingRegime): The current trading regime (LONG_VOL or SHORT_VOL).

        Returns:
            float: The number of shares to trade. Positive for buy, negative for sell.
        """
        if regime == TradingRegime.LONG_VOL:
            # Standard Hedge: Buy low, sell high. Bring delta back inside the band.
            if current_delta > target_delta + H:
                # Delta is too high, sell shares to bring it down to the upper band edge
                return (target_delta + H) - current_delta
            elif current_delta < target_delta - H:
                # Delta is too low, buy shares to bring it up to the lower band edge
                return (target_delta - H) - current_delta

        elif regime == TradingRegime.SHORT_VOL:
            # Reverse Hedge ("Stop-Loss"): Buy high, sell low.
            # This is synthetically replicating a long gamma position against our short gamma position.
            # The trades lose money, but the goal is for Theta decay to be greater.
            if current_delta > target_delta + H:
                # Delta is positive (market likely went down), buy more to increase delta.
                # This is a "stop-loss" buy order.
                return current_delta - (target_delta + H)
            elif current_delta < target_delta - H:
                # Delta is negative (market likely went up), sell more to decrease delta.
                # This is a "stop-loss" sell order.
                return current_delta - (target_delta - H)

        # Delta is within the optimal band, or regime is FLAT. Do nothing.
        return 0.0