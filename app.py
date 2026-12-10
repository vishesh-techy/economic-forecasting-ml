import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os
from dotenv import load_dotenv
from sklearn.metrics import mean_squared_error
from src.data_loader import EconomicDataCollector
from src.model_engine import ForecastEngine

# --- Initialize Environment ---
# This looks for your .env file and loads the secrets into memory
load_dotenv() 
API_KEY = os.getenv("FRED_API_KEY")

# --- Page Config ---
st.set_page_config(page_title="EconForecaster Pro", layout="wide")
st.title("📈 EconForecaster Pro")

# --- Helper: Production Caching ---
@st.cache_resource
def train_model_with_cache(model_name, _engine, X_train, y_train):
    return _engine.train_model(model_name, X_train, y_train)

# --- 1. Load Data ---
if 'data' not in st.session_state:
    with st.spinner("Connecting to Federal Reserve (FRED) & Fetching 25 Years of History..."):
        
        # Security Check: Prevents the app from crashing if the .env file is missing
        if not API_KEY:
            st.error("❌ API Key not found! Please check your .env file.")
            st.stop()
            
        collector = EconomicDataCollector(fred_api_key=API_KEY) 
        raw = collector.collect_all_indicators()
        st.session_state['data'] = raw
        st.session_state['fallbacks'] = collector.fallbacks

df = st.session_state['data']

# Be upfront when an indicator is running on synthetic demo data instead of FRED
fallbacks = st.session_state.get('fallbacks', {})
if fallbacks:
    details = "; ".join(f"{name}: {reason}" for name, reason in fallbacks.items())
    st.warning(f"⚠️ Demo data in use for {len(fallbacks)} indicator(s). FRED did not return them, "
               f"so their charts and forecasts are not real. {details}")
else:
    st.success("✅ All indicators loaded from FRED (history from 2000)")

# --- 2. Sidebar Controls ---
st.sidebar.header("Configuration")
target = st.sidebar.selectbox("Select Target Variable", df.columns, index=5) 
model_name = st.sidebar.selectbox("Select Model", ["Random Forest", "XGBoost", "LSTM"])
future_months = st.sidebar.slider("Months to Predict", 1, 24, 12)

st.sidebar.write("---")
st.sidebar.subheader("⚡ Stress Testing")
# The new Shock Slider
shock_percent = st.sidebar.slider("Simulate Market Shock (%)", min_value=-50, max_value=50, value=0, step=1, 
                                  help="Injects a sudden % increase/decrease into the first predicted month to see how the model reacts over time.")

# --- 3. Main Execution ---
if st.sidebar.button("Run Forecast"):
    engine = ForecastEngine(df)
    
    # A. Create Sequences
    X, y, full_data_scaled = engine.create_sequences(target)
    
    # B. Split Data
    X_train, X_test, y_train, y_test = engine.train_test_split_time(X, y)
    
    # C. Train Model
    status = st.empty()
    status.write(f"🧠 Training {model_name} on {len(X_train)} historical patterns...")
    
    model = train_model_with_cache(model_name, engine, X_train, y_train)
    
    status.write("✅ Training Complete" if getattr(model, "_is_cached", False) else "✅ Training Complete!")
    
    # D. Test Evaluation
    preds = engine.predict(model, model_name, X_test)
    rmse, mae = engine.evaluate(y_test, preds)
    
    # --- BASELINE COMPARISON ---
    y_test_real = engine.scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    naive_preds = y_test_real[:-1]
    y_test_shifted = y_test_real[1:]
    
    if len(y_test) > 1:
        naive_rmse = np.sqrt(mean_squared_error(y_test_shifted, naive_preds))
        improvement = ((naive_rmse - rmse) / naive_rmse) * 100
    else:
        naive_rmse = rmse
        improvement = 0.0

    # --- E. FORECAST FUTURE (NORMAL & SHOCKED) ---
    future_values = engine.forecast_future(model, model_name, full_data_scaled, steps=future_months)
    
    # Generate Future Dates
    last_date = df.index[-1]
    future_dates = [last_date + pd.DateOffset(months=i+1) for i in range(future_months)]
    
    # --- VISUAL FIX: Anchor lines to the present day ---
    last_actual_value = df[target].iloc[-1]
    plot_future_dates = [last_date] + future_dates
    plot_future_values = [last_actual_value] + list(future_values)
    
    if shock_percent != 0:
        shocked_values = engine.forecast_future(model, model_name, full_data_scaled, steps=future_months, shock_percent=shock_percent)
        # Anchor the shocked line as well
        plot_shocked_values = [last_actual_value] + list(shocked_values)
        max_deviation = np.max(np.abs(shocked_values - future_values))
    
    # --- 4. Visualization ---
    col1, col2, col3 = st.columns(3)
    
    delta_color = "normal" if improvement > 0 else "inverse"
    col1.metric("Model Error (RMSE)", f"{rmse:.4f}", f"{improvement:.1f}% vs Baseline", delta_color=delta_color)
    col2.metric("Baseline Error (Naive)", f"{naive_rmse:.4f}")
    
    if shock_percent == 0:
        col3.metric(f"Prediction for {future_dates[0].strftime('%b %Y')}", f"{future_values[0]:.4f}")
    else:
        col3.metric(f"Max Shock Deviation", f"±{max_deviation:.4f}", f"Shock applied: {shock_percent}%", delta_color="off")
    
    fig = go.Figure()
    
    # Plot History
    subset_date = df.index[-60] 
    mask_hist = df.index > subset_date
    fig.add_trace(go.Scatter(x=df[mask_hist].index, y=df[mask_hist][target], name='Actual History', line=dict(color='white', width=2)))
    
    # Plot Test Predictions
    test_dates = df.index[-len(preds):]
    fig.add_trace(go.Scatter(x=test_dates, y=preds, name='Test Accuracy', line=dict(color='cyan', dash='dot')))
    
    # Plot Normal Future (Using the anchored arrays)
    fig.add_trace(go.Scatter(x=plot_future_dates, y=plot_future_values, name='NORMAL FORECAST', line=dict(color='#00FF00', width=4), mode='lines+markers'))
    
    # Plot Shocked Future (Using the anchored arrays)
    if shock_percent != 0:
        fig.add_trace(go.Scatter(x=plot_future_dates, y=plot_shocked_values, name=f'SHOCKED FORECAST ({shock_percent}%)', 
                                 line=dict(color='red', width=3, dash='dash'), mode='lines+markers'))
    
    fig.update_layout(title=f"AI Forecast: {target} (Next {future_months} Months)", template="plotly_dark", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    
    # --- 5. Explainability ---
    importance_df = engine.get_feature_importance(model, model_name)
    
    if importance_df is not None:
        st.write("---")
        st.subheader(f"🔍 Why did {model_name} make this prediction?")
        fig_imp = go.Figure(go.Bar(x=importance_df['Importance'], y=importance_df['Time Period'], orientation='h', marker=dict(color='cyan')))
        fig_imp.update_layout(title="Importance of Historical Patterns", xaxis_title="Impact Score", template="plotly_dark", height=400)
        st.plotly_chart(fig_imp, use_container_width=True)
        st.info(f"💡 **Insight:** The model relies most heavily on data from **{importance_df.iloc[-1]['Time Period']}**.")
    elif model_name == "LSTM":
        st.write("---")
        st.info("ℹ️ Note: LSTM is a 'Black Box' Neural Network. For explainability, switch to XGBoost.")

else:
    st.info("👈 Select options and click 'Run Forecast'.")
    st.write("### Live Data Feed (Last 5 rows)")
    st.dataframe(df.tail())
    
