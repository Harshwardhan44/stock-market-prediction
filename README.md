# 📈 Stock Market Prediction using Machine Learning

An end-to-end Machine Learning web application to forecast stock closing prices using Linear Regression, Random Forest, and Stacked LSTM neural networks with interactive visualizations.

---

## 🚀 Features

* **Real-time & Historical Data Ingestion** using Yahoo Finance (`yfinance`) API
* **Technical Feature Engineering** with rolling Moving Averages (MA5, MA20, MA100, MA200) and lag features
* **Deep Learning & Classical ML Models**: Stacked LSTM, Random Forest Regressor, and Linear Regression
* **Model Benchmarking** using standard error metrics: MSE, RMSE, and MAE
* **Interactive Frontend Dashboard** built using Streamlit
* **Modular Pipeline** for preprocessing, scaling, sequence building, and prediction
* **Predictive Visualizations** with test set predicted vs. actual price curves

---

## 🛠️ Tech Stack

* **Python**
* **TensorFlow / Keras**
* **Scikit-Learn**
* **Pandas**
* **NumPy**
* **Matplotlib**
* **Streamlit**
* **yfinance**

---

## 📁 Project Structure

```text
stock-market-prediction/
├── .gitignore
├── requirements.txt
├── README.md
├── model_pipeline.py
└── app.py
