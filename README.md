# Forecasting US economic indicators with FRED data

EconForecaster Pro is a Streamlit app. It takes 25 years of US economic data from the Federal Reserve (FRED), forecasts what comes next, and lets you throw a shock at it to see what happens.

It comes from my machine learning internship at MNIT Jaipur (June–July 2025). I did the data pipeline and the dashboard, and demoed the progress to my mentors every week. The forecasting models were developed under a senior mentor's guidance.

![A what-if shock test in the dashboard](docs/images/shock-test.png)
<sub>A what-if test. The green line is the normal forecast and the red line shows what happens after a sudden +29% shock in the first month.</sub>

## What it does

- It fetches eight monthly indicators from the FRED API, going back to 2000: unemployment rate, consumer spending, PCE price growth, retail sales, consumer sentiment, personal income, disposable income and apparel CPI.
- You can pick one of three models: Random Forest, XGBoost or LSTM. Each one predicts next month from the previous six.
- Every forecast is scored against a simple baseline, "next month = this month", so you can see if the model actually helps.
- For the two tree models, a chart shows which past months mattered most to the prediction.
- A slider adds a sudden shock of up to ±50% so you can see how the forecast reacts.
- If FRED doesn't return an indicator, the app fills in with synthetic demo data so it keeps running. It also warns you which indicators are affected and why.

## Screenshots

**Start screen.** The most recent rows of data, shown as soon as loading finishes.

![Start screen with the live data feed table](docs/images/live-data-feed.png)

**Forecast view.** The model's error sits right next to the baseline's, so you can see if the model is worth using.

![Forecast view with model error, baseline error and next-month prediction](docs/images/forecast.png)

**Controls.** Pick an indicator, a model and how far ahead to forecast. Then set a shock, if you want one, and run it.

<img src="docs/images/controls.png" alt="Sidebar controls for indicator, model and forecast length" width="380"> <img src="docs/images/stress-test-controls.png" alt="Shock slider and Run Forecast button" width="380">

> **About these screenshots:** these are from an early run where FRED didn't return some of the series, so part of what you see is demo data. That's also why each month shows up twice on the start screen. I fixed that after this run: every month now gets one row, and the app warns you whenever it's using demo data. The layout is the same, but with a working API key the lines follow the real indicator.

## How it works

1. **Collect.** `src/data_loader.py` pulls each indicator from FRED as a monthly series and fills any gaps with the last known value.
2. **Window.** The indicator you pick is scaled to a 0–1 range and cut into six-month windows. Each window is used to predict the month that follows it.
3. **Split by time.** The most recent 10% of months are held back for testing. The split is chronological, so the model never sees the future while it trains.
4. **Train and score.** The model you choose is trained and scored with RMSE, side by side with the "next month = this month" baseline.
5. **Forecast.** The model predicts up to 24 months ahead, feeding each prediction back in as input for the next one. If you set a shock, it's applied to the first forecast month so you can watch it carry forward.

## Good to know

- Each indicator is forecasted from its own history only, the other seven aren't used.
- Longer forecasts are built on earlier predictions so the error grows the further out you go. Don't trust month 24 too much.
- The app needs a FRED API key to start. Keys are free and take a minute to get.

## From development

A few snapshots from while it was being built.

**Data collector, early run.** Every series reports that it needs a FRED API key and falls back to demo data. The key in the editor is covered.

![Terminal output of an early data collection run](docs/images/dev-terminal-data-collection.png)

**Back to real units.** A notebook step that turns a scaled model output into a real figure, here retail sales, using an example value.

<img src="docs/images/dev-notebook-inverse-scaling.png" alt="Notebook code that inverse-transforms a scaled prediction" width="560">

**Indicator list.** A list of indicators from early in the project. The app today uses the eight FRED series listed above.

<img src="docs/images/dev-indicator-list.png" alt="Table of indicators from early in the project" width="351">

## Tech stack

Python · Pandas · scikit-learn · XGBoost · TensorFlow/Keras · Streamlit · Plotly

## Run it locally

```bash
git clone https://github.com/vishesh-techy/economic-forecasting-ml.git
cd economic-forecasting-ml
pip install -r requirements.txt
echo "FRED_API_KEY=your_key_here" > .env   # free key: https://fred.stlouisfed.org/docs/api/api_key.html
streamlit run app.py
```

The `.env` file is git-ignored, so your key stays on your machine.

## Project structure

```
app.py                 Streamlit dashboard
src/data_loader.py     FRED data collection
src/model_engine.py    Training, forecasting and evaluation
docs/images/           Screenshots used in this README
```

---

Vishesh Gyanchandani · [LinkedIn](https://www.linkedin.com/in/vishesh-gyanchandanii) · vigyan86@gmail.com
