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

    def get_fred_data(self, series_id, start_date="2000-01-01"):
        """Fetches data from FRED. Defaults to year 2000 for better ML training."""
        if not self.fred_api_key:
            return self._generate_demo_data(series_id, start_date)
        
        params = {
            'series_id': series_id, 'api_key': self.fred_api_key, 'file_type': 'json',
            'observation_start': start_date, 'frequency': 'm', 'aggregation_method': 'avg'
        }
        try:
            response = requests.get(self.base_fred_url, params=params)
            data = response.json()
            if 'observations' in data:
                df = pd.DataFrame(data['observations'])
                df['date'] = pd.to_datetime(df['date'])
                df['value'] = pd.to_numeric(df['value'], errors='coerce')
                return df.set_index('date')['value']
        except:
            pass
        return self._generate_demo_data(series_id, start_date)
    
    def _generate_demo_data(self, series_id, start_date):
        date_range = pd.date_range(start=start_date, end=datetime.now(), freq='M')
        return pd.Series(np.random.normal(100, 10, len(date_range)), index=date_range)
    
    def collect_all_indicators(self, start_date="2000-01-01"):
        data_dict = {}
        for name, series_id in self.fred_series.items():
            data_dict[name] = self.get_fred_data(series_id, start_date)
        df = pd.DataFrame(data_dict).fillna(method='ffill')
        return df

    def prepare_lstm_data(self, df):
        # Deprecated: Logic moved to ForecastEngine, but kept for compatibility
        return df, None