# 📈 Stock Market Prediction & Comparative Analysis using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning and Deep Learning system designed to ingest historical stock market data, perform statistical feature engineering, and forecast stock closing prices. The project benchmarks three distinct paradigms—**Linear Regression** (Baseline), **Random Forest Regressor** (Ensemble Learning), and **Stacked Long Short-Term Memory (LSTM)** networks (Deep Recurrent Architecture)—served through an interactive **Streamlit** web application.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [System Architecture & Pipeline](#-system-architecture--pipeline)
- [Models & Technical Implementation](#-models--technical-implementation)
- [Performance Benchmarking](#-performance-benchmarking)
- [Project Structure](#-project-structure)
- [Installation & Local Setup](#-installation--local-setup)
- [Future Enhancements](#-future-enhancements)

---

## 🔬 Project Overview

Predicting stock market movements is an inherently complex challenge due to market volatility, non-linear dynamics, and external macroeconomic indicators. This project provides an open, reproducible, and comparative framework that:
- Ingests real-time and historical OHLCV data using the Yahoo Finance API (`yfinance`).
- Extracts rolling technical indicators ($MA_5, MA_{20}, MA_{100}, MA_{200}$) and daily percentage returns.
- Scales data without temporal leakage using a strict 80:20 chronological train-test split.
- Compares simple regression, ensemble decision trees, and deep recurrent neural networks on standardized error metrics ($MSE$, $RMSE$, $MAE$).
- Provides an intuitive browser UI for real-time inference and metric visualization.

---

## 🏗️ System Architecture & Pipeline

```text
┌─────────────────────────┐
│ Yahoo Finance API       │ ◄── Ticker Symbol & Date Range
└───────────┬─────────────┘
            │ (Raw OHLCV Data)
            ▼
┌─────────────────────────┐
│ Feature Engineering     │ ──► Rolling MAs (5, 20, 100, 200), Pct Change, Lags
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│ Preprocessing & Scaling │ ──► MinMaxScaler [0, 1] (Fit on Train only)
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────┐
│ Model Training & Comparative Inference                  │
├──────────────────┬──────────────────┬───────────────────┤
│ Linear Baseline  │ Random Forest    │ Stacked LSTM (RNN)│
│ (OLS Regression) │ (200 Estimators) │ (128 -> 64 Units) │
└───────────┬──────┴──────────┬───────┴───────────┬───────┘
            └─────────────────┼───────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────┐
│ Performance Evaluation & Streamlit UI Dashboard         │
│ (MSE, RMSE, MAE Metrics & Interactive Forecast Plots)   │
└─────────────────────────────────────────────────────────┘
