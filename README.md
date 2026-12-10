# EconForecaster Pro 📈

A Streamlit app that turns 25 years of US economic data from the Federal Reserve (FRED) into forecasts you can explore and stress-test.

I built this during my machine learning internship at MNIT Jaipur (June–July 2025). My part was the data pipeline and the dashboard, and I demoed the progress to my mentors every week. The forecasting models were developed under a senior mentor's guidance.

![A what-if shock test in the dashboard](docs/images/shock-test.png)
<sub>A what-if test. The green line is the normal forecast and the red line shows what happens after a sudden +29% shock in the first month.</sub>

## What it does

- **Pulls real data:** it fetches eight monthly indicators from the FRED API, going back to 2000: unemployment rate, consumer spending, PCE price growth, retail sales, consumer sentiment, personal income, disposable income and apparel CPI.
- **Compares three models:** Random Forest, XGBoost and LSTM. Each one predicts next month from the previous six.
- **Checks itself against a simple baseline:** every forecast is scored against "next month = this month", so you can see whether the model actually helps.
- **Explains its predictions:** for the tree models, a chart shows which past months mattered most.
- **Runs "what-if" tests:** a slider adds a sudden shock of up to ±50% and shows how the forecast reacts.
- **Tells you when the data isn't real:** if FRED doesn't return an indicator, the app fills the gap with synthetic demo data so it keeps running, and shows a warning that names the affected indicators and the reason.

## Screenshots

**Start screen.** The most recent rows of data, shown as soon as loading finishes.

![Start screen with the live data feed table](docs/images/live-data-feed.png)

**Forecast view.** The model's error sits next to the baseline's, so you can tell at a glance whether the model is earning its keep.

![Forecast view with model error, baseline error and next-month prediction](docs/images/forecast.png)

**Controls.** Pick an indicator, a model and how far ahead to forecast. Then set a shock, if you want one, and run it.

<img src="docs/images/controls.png" alt="Sidebar controls for indicator, model and forecast length" width="380"> <img src="docs/images/stress-test-controls.png" alt="Shock slider and Run Forecast button" width="380">

> **About these screenshots:** they come from an early run where FRED didn't return some of the series, so the app was drawing its built-in demo data for them. You can see the side effect on the start screen, where each month appears twice. The layout is exactly what you'll see, but with a working API key the lines follow the real indicator. That run is why the app now gives each month one row and warns you whenever demo data is in use.

## How it works

1. **Collect.** `src/data_loader.py` pulls each indicator from FRED as a monthly series and fills any gaps with the last known value.
2. **Window.** The indicator you pick is scaled to a 0–1 range and cut into six-month windows. Each window is used to predict the month that follows it.
3. **Split by time.** The most recent 10% of months are held back for testing. The split is chronological, so the model never sees the future while it trains.
4. **Train and score.** The model you choose is trained and scored with RMSE, side by side with the "next month = this month" baseline.
5. **Forecast.** The model predicts up to 24 months ahead, feeding each prediction back in as input for the next one. If you set a shock, it is applied to the first forecast month so you can watch it carry forward.

## Good to know

- Each indicator is forecast from its own history only. The other seven are not used as inputs.
- Longer forecasts build on earlier predictions, so the error grows the further out you go.
- The app needs a FRED API key to start. Keys are free and take a minute to get.

## From development

A few snapshots from while the project was being built.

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
