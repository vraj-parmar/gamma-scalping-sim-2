import pandas as pd
import numpy as np


class OptionsLoader:
    """
    Handles loading and querying of EOD options data from a Parquet file.
    """

    def __init__(self, file_path: str):
        """
        Initializes the loader by loading the options data.

        Args:
            file_path (str): The path to the .parquet file containing options data.
        """
        try:
            self.data = pd.read_parquet(file_path)
        except Exception as e:
            print(f"Error loading Parquet file: {e}")
            self.data = pd.DataFrame() # Initialize with empty DataFrame on failure

        # Convert date columns to datetime objects for efficient filtering and calculations
        if not self.data.empty:
            self.data['QUOTE_DATE'] = pd.to_datetime(self.data['QUOTE_DATE'])
            self.data['EXPIRE_DATE'] = pd.to_datetime(self.data['EXPIRE_DATE'])

    def get_daily_atm_straddle(self, date, target_dte: int = 30):
        """
        Finds the at-the-money (ATM) straddle for a specific date and target DTE.

        The method first filters the data for the given quote date, then finds the
        expiration date closest to the target DTE (Days To Expiration), and finally
        selects the strike price closest to the underlying's price at that time.

        Args:
            date (str or pd.Timestamp): The quote date to look up.
            target_dte (int, optional): The target Days To Expiration. Defaults to 30.

        Returns:
            dict: A dictionary containing the Call and Put details for the ATM straddle.
                  Returns None if no data is found for the given date.
                  The structure is:
                  {
                      'Call': {'Strike', 'Bid', 'Ask', 'Delta', 'Gamma', 'Vega'},
                      'Put': {'Strike', 'Bid', 'Ask', 'Delta', 'Gamma', 'Vega'}
                  }
        """
        if self.data.empty:
            return None

        # 1. Filter data for the specific quote date
        quote_date = pd.to_datetime(date)
        daily_options = self.data[self.data['QUOTE_DATE'] == quote_date].copy()

        if daily_options.empty:
            return None  # No data for this date

        # 2. Find the expiration date closest to the target DTE
        daily_options['DTE'] = (daily_options['EXPIRE_DATE'] - daily_options['QUOTE_DATE']).dt.days
        closest_dte = daily_options.iloc[(daily_options['DTE'] - target_dte).abs().argmin()]['DTE']
        options_at_closest_expiry = daily_options[daily_options['DTE'] == closest_dte]

        # 3. Find the strike price closest to the underlying price (ATM)
        underlying_price = options_at_closest_expiry['UNDERLYING_LAST'].iloc[0]
        atm_option_row = options_at_closest_expiry.iloc[
            (options_at_closest_expiry['STRIKE'] - underlying_price).abs().argmin()
        ]

        # 4. Extract and return the call and put details for the straddle
        # Note: Vega is not present in the source data and is returned as NaN.
        straddle = {
            'QUOTE_DATE': atm_option_row['QUOTE_DATE'],
            'EXPIRE_DATE': atm_option_row['EXPIRE_DATE'],
            'UNDERLYING_LAST': atm_option_row['UNDERLYING_LAST'],
            'Call': {
                'Strike': atm_option_row['STRIKE'],
                'Bid': atm_option_row['C_BID'],
                'Ask': atm_option_row['C_ASK'],
                'Delta': atm_option_row['C_DELTA'],
                'Gamma': atm_option_row['C_GAMMA'],
                'Vega': np.nan
            },
            'Put': {
                'Strike': atm_option_row['STRIKE'],
                'Bid': atm_option_row['P_BID'],
                'Ask': atm_option_row['P_ASK'],
                'Delta': atm_option_row['P_DELTA'],
                'Gamma': atm_option_row['P_GAMMA'],
                'Vega': np.nan
            }
        }

        return straddle