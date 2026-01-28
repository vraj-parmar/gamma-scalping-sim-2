import pandas as pd
import os
import glob


class IntradayLoader:
    """
    Handles loading and processing of intraday SPX data from HistData CSVs.
    """

    def __init__(self):
        """
        Initializes the loader with an empty DataFrame to store the data.
        """
        self.data = pd.DataFrame()

    def load_data(self, folder_path: str):
        """
        Loads all .csv files from a specified folder, processes them, and
        stores them in a single DataFrame.

        Processing includes:
        - Parsing date and time into a single UTC datetime index.
        - Creating a 'synthetic_spy_price' column (SPX Close / 10).
        - Filtering data to standard US market hours (9:30 AM to 4:00 PM EST).

        Args:
            folder_path (str): Path to the folder containing the CSV files.
        """
        csv_files = glob.glob(os.path.join(folder_path, '*.csv'))
        if not csv_files:
            print(f"Warning: No CSV files found in '{folder_path}'.")
            return

        df_list = []
        for file_path in csv_files:
            # Read CSV with specified column names
            df = pd.read_csv(
                file_path,
                header=None,
                names=['Date', 'Time', 'Open', 'High', 'Low', 'Close', 'Volume']
            )

            # 1. Combine Date and Time into a single datetime column
            datetime_str = df['Date'] + ' ' + df['Time']
            # The HistData source is in EST. We localize to 'America/New_York'
            # which correctly handles both EST and EDT.
            dt_index_est = pd.to_datetime(datetime_str, format='%Y.%m.%d %H:%M').dt.tz_localize('America/New_York')

            # 2. Convert to UTC as required and set as index
            df.index = dt_index_est.dt.tz_convert('UTC')

            # 3. Filter to US Market Hours (09:30 to 16:00 EST)
            # We use the localized EST index for accurate time-based filtering.
            df = df.loc[df.index.tz_convert('America/New_York').time >= pd.to_datetime('09:30').time()]
            df = df.loc[df.index.tz_convert('America/New_York').time <= pd.to_datetime('16:00').time()]

            df_list.append(df)

        # Concatenate all data, drop original date/time columns, and sort
        self.data = pd.concat(df_list).drop(columns=['Date', 'Time']).sort_index()

        # 4. Create the synthetic SPY price as a proxy
        self.data['synthetic_spy_price'] = self.data['Close'] / 10.0

    def get_minute_bars(self, date):
        """
        Retrieves the DataFrame of minute bars for a specific calendar date.

        Args:
            date (str or pd.Timestamp): The date for which to retrieve data.

        Returns:
            pd.DataFrame: A DataFrame containing all minute bars for the requested date.
                          Returns an empty DataFrame if no data is found.
        """
        if self.data.empty:
            return pd.DataFrame()

        lookup_date = pd.to_datetime(date).date()
        # We must convert the UTC index to a specific timezone (like EST) to get the correct 'date'
        return self.data[self.data.index.tz_convert('America/New_York').date == lookup_date]