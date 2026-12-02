# 📈 Stock Market Prediction using Machine Learning

An end-to-end Machine Learning web application and REST API to forecast stock closing prices using Linear Regression, Random Forest, and Stacked LSTM neural networks with interactive visualizations.

| 🚀 Features |
| :--- |
| • **Real-time & Historical Data Ingestion** using Yahoo Finance (`yfinance`) API<br>• **Technical Feature Engineering** with rolling Moving Averages (`MA5`, `MA20`, `MA100`, `MA200`) and lag features<br>• **Deep Learning & Classical ML Models**: Stacked LSTM, Random Forest Regressor, and Linear Regression<br>• **Artifact Export & Inference**: Stacked LSTM trained on 60-day sequence windows with saved Keras model and scaler artifacts<br>• **FastAPI REST Inference Service**: `/health` and `/predict` endpoints with Pydantic validation and automated `pytest` tests<br>• **Interactive Frontend Dashboard** built using Streamlit<br>• **Modular Pipeline** for preprocessing, feature extraction, training, and prediction<br>• **Predictive Visualizations** with test set predicted vs. actual price curves |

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