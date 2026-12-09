# EconForecaster Pro 📈

A Streamlit app that turns 25 years of US economic data from the Federal Reserve (FRED) into forecasts you can explore and stress-test.

Built during my machine learning internship at MNIT Jaipur (June–July 2025). I worked on the data pipeline and the dashboard and presented weekly demos to my mentors. The forecasting models were developed under a senior mentor's guidance.

## What it does

- **Pulls real data:** fetches eight monthly indicators from the FRED API, starting in 2000. They are unemployment rate, consumer spending, PCE price growth, retail sales, consumer sentiment, personal income, disposable income and apparel CPI.
- **Compares three models:** Random Forest, XGBoost and LSTM. Each one predicts next month from the previous six.
- **Checks itself against a simple baseline:** every forecast is scored against "next month = this month", so you can see whether the model actually helps.
- **Explains its predictions:** for the tree models, a chart shows which past months mattered most.
- **Runs "what-if" tests:** a slider adds a sudden shock of up to ±50% and shows how the forecast reacts.
- **Stays up during outages:** if FRED can't be reached, the app falls back to synthetic demo data so it doesn't crash.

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
