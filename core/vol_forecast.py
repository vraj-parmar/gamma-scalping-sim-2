import pandas as pd
import numpy as np
from arch import arch_model


class GarchForecaster:
    """
    A class to forecast volatility using a GARCH(1,1) model.

    This class wraps the `arch` library to fit a GARCH(1,1) model to a
    series of financial returns and then predict the next day's annualized
    volatility.

    The returns are scaled by 100 before fitting for better numerical
    stability during the optimization process, as is common practice.
    """

    def __init__(self, trading_days_per_year: int = 252):
        """
        Initializes the GarchForecaster.

        Args:
            trading_days_per_year (int): The number of trading days to use for annualizing volatility.
        """
        self._model_fit = None
        self._trading_days_per_year = trading_days_per_year

    def fit_model(self, returns_series: pd.Series):
        """
        Fits a GARCH(1,1) model to the provided returns series.

        Args:
            returns_series (pd.Series): A pandas Series of daily log returns.
                                        The series should be sorted by date in ascending order.
        """
        # Scale returns by 100 for numerical stability, a common practice for GARCH.
        scaled_returns = returns_series.dropna() * 100

        # Define the GARCH(1,1) model.
        # 'p' and 'q' are the orders of the GARCH and ARCH terms, respectively.
        model = arch_model(scaled_returns, p=1, q=1, vol='Garch', dist='Normal')

        # Fit the model. `disp='off'` suppresses the convergence output.
        self._model_fit = model.fit(disp='off')

    def predict_next_day_vol(self) -> float:
        """
        Predicts the next day's annualized volatility based on the fitted model.

        Returns:
            float: The annualized volatility forecast for the next day.

        Raises:
            RuntimeError: If the model has not been fitted yet.
        """
        if self._model_fit is None:
            raise RuntimeError("Model has not been fitted. Please call fit_model() first.")

        # Forecast one step ahead.
        forecast = self._model_fit.forecast(horizon=1)
        # The variance is scaled by 100^2, so we divide by 10000.
        daily_variance = forecast.variance.iloc[-1, 0] / (100 ** 2)
        annualized_vol = np.sqrt(daily_variance) * np.sqrt(self._trading_days_per_year)
        return annualized_vol