# Economic Forecasting Pipeline 📈

A machine learning-based forecasting system developed as a **Final Year Project**. This application leverages **XGBoost** and **LSTM** (Long Short-Term Memory) models to predict key economic indicators using 25 years of historical data from the Federal Reserve (FRED).

## 🛠️ Tech Stack
* **Models:** XGBoost, LSTM (TensorFlow/Keras), Random Forest
* **Data Source:** FRED API (Federal Reserve Economic Data)
* **Interface:** Streamlit
* **Analysis:** Pandas, Plotly, Scikit-learn

## 🚀 Features
* **Real-time Data Fetching:** Automated collection of GDP, Unemployment, and CPI data.
* **Hybrid Modeling:** Comparative analysis between Gradient Boosting and Deep Learning architectures.
* **Stress Testing:** Interactive dashboard to simulate economic "shocks" and see predicted outcomes.

## ⚙️ Local Setup
1. Clone the repo: `git clone https://github.com/vishesh-techy/economic-forecasting-ml.git`
2. Install requirements: `pip install -r requirements.txt`
3. Add your FRED API key to a `.env` file.
4. Run the app: `streamlit run app.py`