import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam  
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler

class ForecastEngine:
    def __init__(self, data):
        self.data = data
        self.scaler = MinMaxScaler()
        # Six months of history per prediction: short enough to pick up recent changes quickly
        self.seq_length = 6
        
    def create_sequences(self, target_col):
        # Drop missing months before scaling so no NaNs reach the model
        df = self.data[[target_col]].copy().dropna()
        
        if len(df) == 0:
            raise ValueError(f"Target '{target_col}' has no valid data!")
            
        data_scaled = self.scaler.fit_transform(df)
        
        X, y = [], []
        for i in range(self.seq_length, len(data_scaled)):
            X.append(data_scaled[i-self.seq_length:i, 0]) 
            y.append(data_scaled[i, 0])
            
        return np.array(X), np.array(y), data_scaled

    def train_test_split_time(self, X, y, test_size=0.1):
        # Split by time, not at random, so the test months all come after the training months
        split = int(len(X) * (1 - test_size))
        return X[:split], X[split:], y[:split], y[split:]

    def train_model(self, model_type, X_train, y_train):
        if model_type == 'LSTM':
            X_train_lstm = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
            
            model = Sequential([
                LSTM(64, return_sequences=True, input_shape=(self.seq_length, 1)),
                Dropout(0.2),
                LSTM(32, activation='relu'),
                Dense(1)
            ])
            
            # Clip gradients: without it, training sometimes blew up to NaN on spiky series
            optimizer = Adam(learning_rate=0.001, clipvalue=1.0)
            
            model.compile(optimizer=optimizer, loss='mse')
            model.fit(X_train_lstm, y_train, epochs=50, batch_size=16, verbose=0)
            
        elif model_type == 'XGBoost':
            model = xgb.XGBRegressor(n_estimators=500, learning_rate=0.01, max_depth=3)
            model.fit(X_train, y_train)
            
        elif model_type == 'Random Forest':
            model = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42)
            model.fit(X_train, y_train)
            
        return model

    def predict(self, model, model_type, X_test):
        if model_type == 'LSTM':
            X_test_mod = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
            preds_scaled = model.predict(X_test_mod).flatten()
        else:
            preds_scaled = model.predict(X_test)
            
        # Replace any NaN predictions with the mean of the rest
        if np.isnan(preds_scaled).any():
            preds_scaled = np.nan_to_num(preds_scaled, nan=np.nanmean(preds_scaled))
            
        dummy = np.zeros((len(preds_scaled), 1))
        dummy[:, 0] = preds_scaled
        return self.scaler.inverse_transform(dummy).flatten()

    def forecast_future(self, model, model_type, full_data_scaled, steps=6, shock_percent=0.0):
        """Forecast `steps` months ahead, feeding each prediction back in.
        If shock_percent is set, it is applied to the first forecast month only."""
        future_preds = []
        current_window = full_data_scaled[-self.seq_length:].flatten()
        
        for step in range(steps):
            if model_type == 'LSTM':
                input_seq = current_window[-self.seq_length:].reshape((1, self.seq_length, 1))
                pred_scaled = model.predict(input_seq, verbose=0)[0, 0]
            else:
                input_seq = current_window[-self.seq_length:].reshape((1, self.seq_length))
                pred_scaled = model.predict(input_seq)[0]
            
            # If the model returns NaN, repeat the last value instead
            if np.isnan(pred_scaled):
                pred_scaled = current_window[-1]
                
            # Apply the shock to the first forecast month only
            if shock_percent != 0.0 and step == 0:
                # Back to real units, apply the percentage, then scale again
                dummy = np.zeros((1, 1))
                dummy[0, 0] = pred_scaled
                pred_real = self.scaler.inverse_transform(dummy)[0, 0]
                
                shocked_pred_real = pred_real * (1 + (shock_percent / 100.0))
                
                dummy[0, 0] = shocked_pred_real
                pred_scaled = self.scaler.transform(dummy)[0, 0]
                
            future_preds.append(pred_scaled)
            
            # The next step uses this prediction (shocked or not) as its latest month
            current_window = np.append(current_window, pred_scaled)
            
        return self.scaler.inverse_transform(np.array(future_preds).reshape(-1, 1)).flatten()

    def evaluate(self, y_true, y_pred):
        if np.isnan(y_pred).any():
            y_pred = np.nan_to_num(y_pred, nan=0.0)
            
        y_true_real = self.scaler.inverse_transform(y_true.reshape(-1, 1)).flatten()
        return np.sqrt(mean_squared_error(y_true_real, y_pred)), mean_absolute_error(y_true_real, y_pred)

    def get_feature_importance(self, model, model_type):
        if model_type not in ['XGBoost', 'Random Forest']:
            return None
        feature_names = [f"{self.seq_length-i} Months Ago" for i in range(self.seq_length)]
        return pd.DataFrame({
            'Time Period': feature_names,
            'Importance': model.feature_importances_
        }).sort_values(by='Importance', ascending=True)
