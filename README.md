# 📈 Stock Market Prediction using Machine Learning

An end-to-end Machine Learning web application and REST API to forecast next-day stock closing prices using Linear Regression, Random Forest, and Stacked LSTM neural networks with interactive visualizations.

## 🚀 Features

* **Real-time & Historical Data Ingestion** using Yahoo Finance (`yfinance`) API
* **Technical Feature Engineering** with rolling Moving Averages (`MA5`, `MA20`), daily percentage change (`Pct_Change`), lag features (`Lag1`, `Lag2`), and trading volume
* **Baselines & ML / Deep Learning Models**: Naive persistence baseline (`Today = Tomorrow`), Linear Regression, Random Forest Regressor, and Stacked LSTM (64 and 32 units with Dropout and Dense layers) using 60-day lookback windows
* **Leak-Free Preprocessing & Artifact Export**: `MinMaxScaler` fitted strictly on the chronological training split with saved `artifacts/lstm_model.keras` and `artifacts/scaler.joblib`
* **FastAPI REST Inference Service**: `/health` and `/predict` endpoints with Pydantic validation and mocked `pytest` unit tests
* **Interactive Streamlit Dashboard**: Displays engineered data, `MA5`/`MA20` trend plots, 4-model evaluation metrics (MSE, RMSE, MAE), and test-set predicted vs. actual price curves

## 💻 Tech Stack

* **Python**
* **FastAPI & Uvicorn**
* **Pytest**
* **TensorFlow / Keras & Joblib**
* **Scikit-Learn**
* **Pandas & NumPy**
* **Matplotlib**
* **Streamlit**
* **yfinance**

## 📁 Project Structure

```text
stock-market-prediction/
├── .gitignore
├── pytest.ini
├── requirements.txt
├── README.md
├── model_pipeline.py
├── app.py
├── api.py
└── tests/
    └── test_api.py
```

## ⚙️ Installation & Setup

1. Clone the repository:
   ```bash
   git clone [https://github.com/Harshwardhan44/stock-market-prediction.git](https://github.com/Harshwardhan44/stock-market-prediction.git)
   cd stock-market-prediction
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```

## REST API & Testing

### 1. Train & Export Model Artifacts
```bash
python model_pipeline.py
```
Trains the models using a leak-free chronological train-split scaler fit, prints evaluation metrics alongside a naive persistence baseline, and saves `artifacts/lstm_model.keras` and `artifacts/scaler.joblib`.

### 2. Start the FastAPI Server
```bash
uvicorn api:app --reload
```
Open `http://127.0.0.1:8000/docs` for interactive Swagger documentation.
* `GET /health` — Readiness check (`{"status": "ok"}`)
* `POST /predict` — Predicts the next-day closing price from an 80+ day `close` and `volume` series

### 3. Run Automated Tests
```bash
pytest -v
```
Tests run with mocked model and scaler artifacts so they pass on a fresh clone without requiring local training first.

## Limitations & Evaluation Notes

* **Price-Scale & Ticker Scope:** The default serialized model and scaler artifacts are trained on historical `AAPL` data (`2020-01-01` to `2025-01-01`) and reflect that price scale. Passing series in a very different price range or asset class without retraining or per-ticker normalization will produce uncalibrated predictions.
* **Baseline Comparison:** On daily closing price forecasting, a naive persistence baseline (`Tomorrow = Today`) is a strong benchmark to beat. Future iterations can explore forecasting returns/percentage changes, walk-forward validation, and hyperparameter tuning.
* **Disclaimer:** This project is for educational and demonstration purposes only and is not financial or investment advice.