# EconForecaster Pro 📈

A Streamlit app that turns 25 years of US economic data from the Federal Reserve (FRED) into forecasts you can explore and stress-test.

I built this during my machine learning internship at MNIT Jaipur (June–July 2025). My part was the data pipeline and the dashboard, and I demoed the progress to my mentors every week. The forecasting models were developed under a senior mentor's guidance.

## What it does

- **Pulls real data:** it fetches eight monthly indicators from the FRED API, going back to 2000: unemployment rate, consumer spending, PCE price growth, retail sales, consumer sentiment, personal income, disposable income and apparel CPI.
- **Compares three models:** Random Forest, XGBoost and LSTM. Each one predicts next month from the previous six.
- **Checks itself against a simple baseline:** every forecast is scored against "next month = this month", so you can see whether the model actually helps.
- **Explains its predictions:** for the tree models, a chart shows which past months mattered most.
- **Runs "what-if" tests:** a slider adds a sudden shock of up to ±50% and shows how the forecast reacts.
- **Stays up during outages:** if FRED can't be reached, the app falls back to synthetic demo data instead of crashing.

## How it works

1. **Collect.** `src/data_loader.py` pulls each indicator from FRED as a monthly series and fills any gaps with the last known value.
2. **Window.** The indicator you pick is scaled to a 0–1 range and cut into six-month windows. Each window is used to predict the month that follows it.
3. **Split by time.** The most recent 10% of months are held back for testing. The split is chronological, so the model never sees the future while it trains.
4. **Train and score.** The model you choose is trained and scored with RMSE, side by side with the "next month = this month" baseline.
5. **Forecast.** The model predicts up to 24 months ahead, feeding each prediction back in as input for the next one. If you set a shock, it is applied to the first forecast month so you can watch it carry forward.

## Good to know

- Each indicator is forecast from its own history only. The other seven are not used as inputs.
- Longer forecasts build on earlier predictions, so the error grows the further out you go.

## Tech stack

Python · Pandas · scikit-learn · XGBoost · TensorFlow/Keras · Streamlit · Plotly

## Run it locally

```bash
git clone https://github.com/vishesh-techy/economic-forecasting-ml.git
cd economic-forecasting-ml
pip install -r requirements.txt python-dotenv
echo "FRED_API_KEY=your_key_here" > .env   # free key: https://fred.stlouisfed.org/docs/api/api_key.html
streamlit run app.py
```

## Project structure

```
app.py                 Streamlit dashboard
src/data_loader.py     FRED data collection
src/model_engine.py    Training, forecasting and evaluation
```
