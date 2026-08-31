# 📈 Stock Market Prediction using Machine Learning

An end-to-end Machine Learning web application to forecast stock closing prices using Linear Regression, Random Forest, and Stacked LSTM neural networks with interactive visualizations.

| 🚀 Features |
| :--- |
| • **Real-time & Historical Data Ingestion** using Yahoo Finance (`yfinance`) API<br>• **Technical Feature Engineering** with rolling Moving Averages (MA5, MA20, MA100, MA200) and lag features<br>• **Deep Learning & Classical ML Models**: Stacked LSTM, Random Forest Regressor, and Linear Regression<br>• **Pre-trained Architecture & Weights** trained on 60-day sequence windows<br>• **Interactive Frontend Dashboard** built using Streamlit<br>• **Modular Pipeline** for preprocessing, feature extraction, and prediction<br>• **Predictive Visualizations** with test set predicted vs. actual price curves |

| 💻 Tech Stack |
| :--- |
| • **Python**<br>• **TensorFlow / Keras**<br>• **Scikit-Learn**<br>• **Pandas**<br>• **NumPy**<br>• **Matplotlib**<br>• **Streamlit**<br>• **yfinance** |

| 📁 Project Structure |
| :--- |
| ```text<br>stock-market-prediction/<br>├── .gitignore<br>├── requirements.txt<br>├── README.md<br>├── model_pipeline.py<br>└── app.py<br>``` |

| ⚙️ Installation & Setup |
| :--- |
| **Clone the repository:**<br>```bash<br>git clone [https://github.com/Harshwardhan44/stock-market-prediction.git](https://github.com/Harshwardhan44/stock-market-prediction.git)<br>```<br><br>**Navigate to project:**<br>```bash<br>cd stock-market-prediction<br>```<br><br>**Install dependencies:**<br>```bash<br>pip install -r requirements.txt<br>```<br><br>**Run the application:**<br>```bash<br>streamlit run app.py<br>```<br><br>**Open frontend:**<br>Open `http://localhost:8501` in your browser. |

| 🎯 Functionality |
| :--- |
| • **Input Stock Ticker:** Provide any valid equity symbol (e.g., `AAPL`, `TCS.NS`, `RELIANCE.NS`)<br>• **Select Date Range:** Pick custom start and end dates for historical data<br>• **System processes data:** Automatically cleans missing values, extracts technical indicators, and normalizes features<br>• **Multi-Model Training & Forecasting:** Generates price forecasts using Linear Regression, Random Forest, and LSTM<br>• **Predicted results & metrics:** Performance metrics (MSE, RMSE, MAE) and charts are rendered directly on the interface |

| 🗄️ Dataset |
| :--- |
| **Yahoo Finance API (`yfinance`)**<br>Historical Open, High, Low, Close, and Volume (OHLCV) equity datasets.<br>*Dataset is retrieved dynamically via API calls.* |

| 👤 Author |
| :--- |
| **Harshwardhan Singh** |

| 📜 License |
| :--- |
| This project is for educational purposes |
