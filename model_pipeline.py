import os
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential


def fetch_stock_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        raise ValueError(f"No data found for symbol '{ticker}'.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data['MA5'] = data['Close'].rolling(window=5).mean()
    data['MA20'] = data['Close'].rolling(window=20).mean()
    data['MA100'] = data['Close'].rolling(window=100).mean()
    data['MA200'] = data['Close'].rolling(window=200).mean()
    data['Pct_Change'] = data['Close'].pct_change()
    data['Lag1'] = data['Close'].shift(1)
    data['Lag2'] = data['Close'].shift(2)
    return data.dropna()


def create_sequences(data: np.ndarray, seq_len: int = 60):
    X_seq, y_seq = [], []
    for i in range(seq_len, len(data)):
        X_seq.append(data[i - seq_len : i])
        y_seq.append(data[i, 0])
    return np.array(X_seq), np.array(y_seq)


def inverse_transform_close(
    scaler: MinMaxScaler, predictions: np.ndarray, n_features: int
) -> np.ndarray:
    dummy = np.zeros((len(predictions), n_features))
    dummy[:, 0] = predictions.flatten()
    return scaler.inverse_transform(dummy)[:, 0]


def train_and_evaluate_all(
    df: pd.DataFrame, seq_len: int = 60, save_artifacts: bool = False
):
    feature_cols = [
        'Close',
        'MA5',
        'MA20',
        'Pct_Change',
        'Lag1',
        'Lag2',
        'Volume',
    ]
    sub_df = df[feature_cols].copy()

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(sub_df)
    n_features = len(feature_cols)

    X_all, y_all = create_sequences(scaled_data, seq_len=seq_len)
    split_idx = int(len(X_all) * 0.80)

    X_train_lstm, X_test_lstm = X_all[:split_idx], X_all[split_idx:]
    y_train_lstm, y_test_lstm = y_all[:split_idx], y_all[split_idx:]

    X_train_flat = X_train_lstm[:, -1, 1:]
    X_test_flat = X_test_lstm[:, -1, 1:]

    lr = LinearRegression()
    lr.fit(X_train_flat, y_train_lstm)
    pred_lr_scaled = lr.predict(X_test_flat)

    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train_flat, y_train_lstm)
    pred_rf_scaled = rf.predict(X_test_flat)

    lstm_model = Sequential([
        LSTM(
            128,
            return_sequences=True,
            input_shape=(seq_len, scaled_data.shape[1]),
        ),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1),
    ])
    lstm_model.compile(optimizer='adam', loss='mean_squared_error')
    early_stop = EarlyStopping(
        monitor='val_loss', patience=4, restore_best_weights=True
    )
    lstm_model.fit(
        X_train_lstm,
        y_train_lstm,
        epochs=40,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=0,
    )

    if save_artifacts:
        os.makedirs('artifacts', exist_ok=True)
        lstm_model.save('artifacts/lstm_model.keras')
        joblib.dump(scaler, 'artifacts/scaler.joblib')

    pred_lstm_scaled = lstm_model.predict(X_test_lstm, verbose=0)

    y_test_actual = inverse_transform_close(
        scaler, y_test_lstm, n_features=n_features
    )
    y_pred_lr = inverse_transform_close(
        scaler, pred_lr_scaled, n_features=n_features
    )
    y_pred_rf = inverse_transform_close(
        scaler, pred_rf_scaled, n_features=n_features
    )
    y_pred_lstm = inverse_transform_close(
        scaler, pred_lstm_scaled, n_features=n_features
    )

    def get_metrics(actual, pred):
        mse = mean_squared_error(actual, pred)
        return {
            'MSE': mse,
            'RMSE': np.sqrt(mse),
            'MAE': mean_absolute_error(actual, pred),
            'Predictions': pred,
        }

    return {
        'Linear Regression': get_metrics(y_test_actual, y_pred_lr),
        'Random Forest': get_metrics(y_test_actual, y_pred_rf),
        'LSTM': get_metrics(y_test_actual, y_pred_lstm),
        'Actual': y_test_actual,
        'Test_Dates': df.index[-len(y_test_actual) :],
    }


if __name__ == '__main__':
    raw_df = fetch_stock_data('AAPL', '2020-01-01', '2025-01-01')
    feat_df = add_features(raw_df)
    train_and_evaluate_all(feat_df, save_artifacts=True)
    print('Saved artifacts/lstm_model.keras and artifacts/scaler.joblib')