# 📈 Stock Market Prediction using Machine Learning

An end-to-end Machine Learning web application and REST API to forecast stock closing prices using Linear Regression, Random Forest, and Stacked LSTM neural networks with interactive visualizations.

| 🚀 Features |
| :--- |
| • **Real-time & Historical Data Ingestion** using Yahoo Finance (`yfinance`) API<br>• **Technical Feature Engineering** with rolling Moving Averages (`MA5`, `MA20`, `MA100`, `MA200`), percentage change, and lag features<br>• **Baselines & ML / Deep Learning Models**: Naive persistence baseline (`Today=Tomorrow`), Linear Regression, Random Forest Regressor, and Stacked LSTM<br>• **Leak-Free Preprocessing & Artifact Export**: `MinMaxScaler` fit strictly on the training split with saved `artifacts/lstm_model.keras` and `artifacts/scaler.joblib`<br>• **FastAPI REST Inference Service**: `/health` and `/predict` endpoints with Pydantic input validation and mocked `pytest` tests<br>• **Interactive Frontend Dashboard** built using Streamlit<br>• **Predictive Visualizations** with test set predicted vs. actual price curves |

| 💻 Tech Stack |
| :--- |
| • **Python**<br>• **FastAPI & Uvicorn**<br>• **Pytest**<br>• **TensorFlow / Keras & Joblib**<br>• **Scikit-Learn**<br>• **Pandas**<br>• **NumPy**<br>• **Matplotlib**<br>• **Streamlit**<br>• **yfinance** |

| 📁 Project Structure |
| :--- |
| ```text<br>stock-market-prediction/<br>├── .gitignore<br>├── requirements.txt<br>├── README.md<br>├── model_pipeline.py<br>├── app.py<br>├── api.py<br>└── tests/<br>    └── test_api.py<br>``` |

| ⚙️ Installation & Setup |
| :--- |
| 1. Clone the repository:<br>```bash<br>git clone [https://github.com/Harshwardhan44/stock-market-prediction.git](https://github.com/Harshwardhan44/stock-market-prediction.git)<br>cd stock-market-prediction<br>```<br>2. Create and activate a virtual environment:<br>```bash<br>python -m venv venv<br>venv\Scripts\activate  # On Windows<br>```<br>3. Install dependencies:<br>```bash<br>pip install -r requirements.txt<br>```<br>4. Run the Streamlit dashboard:<br>```bash<br>streamlit run app.py<br>``` |

## REST API & Testing

### 1. Train & Export Model Artifacts
```bash
python model_pipeline.py
```
Trains the models using a leak-free train-split scaler fit, prints evaluation metrics alongside a naive persistence baseline, and saves `artifacts/lstm_model.keras` and `artifacts/scaler.joblib`[cite: 18].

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
Tests run with mocked model and scaler artifacts so they pass on a fresh clone without requiring local training first[cite: 17].

## Limitations & Evaluation Notes

* **Price-Scale & Ticker Scope:** The default serialized model and scaler artifacts are trained on historical `AAPL` data (`2020-01-01` to `2025-01-01`) and reflect that price scale[cite: 15]. Passing series in a very different price range or asset class without retraining or per-ticker normalization will produce uncalibrated predictions[cite: 15].
* **Baseline Comparison:** On daily closing price forecasting, a naive persistence baseline (`Tomorrow = Today`) is a strong benchmark to beat[cite: 15, 18]. Future iterations can explore forecasting returns/percentage changes, walk-forward validation, and hyperparameter tuning.
* **Disclaimer:** This project is for educational and demonstration purposes only and is not financial or investment advice.