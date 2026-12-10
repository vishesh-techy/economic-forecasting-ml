import pandas as pd
import numpy as np
import requests
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class EconomicDataCollector:
    def __init__(self, fred_api_key=None):
        self.fred_api_key = fred_api_key
        self.base_fred_url = "https://api.stlouisfed.org/fred/series/observations"
        self.fred_series = {
            'PCE_Growth': 'DPCERG3M086SBEA',
            'Disposable_Income': 'DSPI',
            'Consumer_Sentiment': 'UMCSENT',
            'Retail_Sales': 'RSXFS',
            'CPI_Apparel': 'CUUR0000SAA',
            'Unemployment_Rate': 'UNRATE',
            'Personal_Income': 'PI',
            'Consumer_Spending': 'PCE',
        }
        # Indicators that fell back to synthetic demo data, and why
        self.fallbacks = {}

    def get_fred_data(self, series_id, start_date="2000-01-01"):
        """Fetches one monthly series from FRED (from 2000 by default).
        Falls back to synthetic demo data, and records why, if FRED doesn't return it."""
        if not self.fred_api_key:
            return self._fallback(series_id, start_date, "no FRED API key")

        params = {
            'series_id': series_id, 'api_key': self.fred_api_key, 'file_type': 'json',
            'observation_start': start_date, 'frequency': 'm', 'aggregation_method': 'avg'
        }
        try:
            response = requests.get(self.base_fred_url, params=params, timeout=30)
            data = response.json()
        except (requests.RequestException, ValueError) as err:
            # Only the error type is kept: the full message can contain the request URL and API key
            return self._fallback(series_id, start_date, f"request failed ({type(err).__name__})")

        observations = data.get('observations')
        if not observations:
            reason = data.get('error_message') or f"HTTP {response.status_code}, no observations"
            return self._fallback(series_id, start_date, reason)

        df = pd.DataFrame(observations)
        df['date'] = pd.to_datetime(df['date'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        return df.set_index('date')['value']

    def _fallback(self, series_id, start_date, reason):
        name = next((k for k, v in self.fred_series.items() if v == series_id), series_id)
        self.fallbacks[name] = reason
        print(f"WARNING: {name} ({series_id}): {reason}. Using demo data.")
        return self._generate_demo_data(series_id, start_date)

    def _generate_demo_data(self, series_id, start_date):
        # Month-start dates, the same as FRED's monthly data, so demo and real series share one index.
        # (Month-end dates here used to create two rows per month once the series were combined.)
        date_range = pd.date_range(start=start_date, end=datetime.now(), freq='MS')
        return pd.Series(np.random.normal(100, 10, len(date_range)), index=date_range)

    def collect_all_indicators(self, start_date="2000-01-01"):
        self.fallbacks = {}
        data_dict = {}
        for name, series_id in self.fred_series.items():
            data_dict[name] = self.get_fred_data(series_id, start_date)
        df = pd.DataFrame(data_dict).ffill()
        return df

    def prepare_lstm_data(self, df):
        # Deprecated: Logic moved to ForecastEngine, but kept for compatibility
        return df, None
