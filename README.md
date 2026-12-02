# Stock Market Prediction using Machine Learning

An end-to-end Machine Learning web application to forecast stock closing prices using Linear Regression, Random Forest, and Stacked LSTM neural networks.

## Features
- Fetches real-time market data using Yahoo Finance API.
- Implements Linear Regression, Random Forest, and Stacked LSTM models.
- Calculates MSE, RMSE, and MAE for performance comparison.
- Interactive dashboard built with Streamlit.

## Setup Instructions

1. Clone this repository:
   ```bash
   git clone <your-repo-url>
   cd stock-market-prediction

## REST API & Testing

### 1. Train & Export Model Artifacts
```bash
python model_pipeline.py
```
This trains the stacked LSTM and saves `artifacts/lstm_model.keras` and `artifacts/scaler.joblib`.

### 2. Start the FastAPI Server
```bash
uvicorn api:app --reload
```
Open `http://127.0.0.1:8000/docs` for interactive Swagger documentation.

* `GET /health` — Readiness check (`{"status": "ok"}`)
* `POST /predict` — Predicts the next-day closing price from an 80+ day `close` and `volume` series

### 3. Run Automated Tests
```bash
python -m pytest -v
```