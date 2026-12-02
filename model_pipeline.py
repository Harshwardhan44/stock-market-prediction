from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential

FEATURE_COLUMNS = [
    "Close",
    "MA5",
    "MA20",
    "Pct_Change",
    "Lag1",
    "Lag2",
    "Volume",
]
LOOKBACK = 60
ARTIFACTS_DIR = Path("artifacts")


def fetch_and_engineer_features(
    ticker: str = "AAPL",
    start: str = "2020-01-01",
    end: str = "2025-01-01",
) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    data = df[["Close", "Volume"]].copy().dropna()
    data["MA5"] = data["Close"].rolling(window=5).mean()
    data["MA20"] = data["Close"].rolling(window=20).mean()
    data["Pct_Change"] = data["Close"].pct_change()
    data["Lag1"] = data["Close"].shift(1)
    data["Lag2"] = data["Close"].shift(2)
    data["Target"] = data["Close"].shift(-1)
    data = data.dropna().reset_index(drop=True)
    return data


def create_sequences(
    scaled_features: np.ndarray,
    targets: np.ndarray,
    prev_closes: np.ndarray,
    lookback: int = LOOKBACK,
):
    x_seq, y_seq, baseline_seq = [], [], []
    for i in range(lookback, len(scaled_features)):
        x_seq.append(scaled_features[i - lookback : i])
        y_seq.append(targets[i])
        baseline_seq.append(prev_closes[i])
    return np.array(x_seq), np.array(y_seq), np.array(baseline_seq)


def build_stacked_lstm(input_shape: tuple[int, int]) -> Sequential:
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def evaluate_predictions(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    print(f"{name:22s} | MSE: {mse:10.4f} | RMSE: {rmse:8.4f} | MAE: {mae:8.4f}")
    return {"model": name, "mse": float(mse), "rmse": rmse, "mae": mae}


def run_pipeline(
    ticker: str = "AAPL",
    start: str = "2020-01-01",
    end: str = "2025-01-01",
    train_ratio: float = 0.8,
    epochs: int = 15,
    batch_size: int = 32,
    save_artifacts: bool = True,
):
    df = fetch_and_engineer_features(ticker=ticker, start=start, end=end)

    raw_features = df[FEATURE_COLUMNS].values.astype(np.float32)
    raw_targets = df["Target"].values.astype(np.float32)
    raw_prev_close = df["Close"].values.astype(np.float32)

    split_idx = int(len(df) * train_ratio)

    # Fit scaler strictly on training split to prevent data leakage
    scaler = MinMaxScaler()
    scaler.fit(raw_features[:split_idx])
    scaled_features = scaler.transform(raw_features).astype(np.float32)

    x_all, y_all, naive_all = create_sequences(
        scaled_features, raw_targets, raw_prev_close, lookback=LOOKBACK
    )

    seq_split = max(1, int(len(x_all) * train_ratio))
    x_train, x_test = x_all[:seq_split], x_all[seq_split:]
    y_train, y_test = y_all[:seq_split], y_all[seq_split:]
    naive_test = naive_all[seq_split:]

    # Flatten for classical tabular baselines
    x_train_2d = x_train.reshape(len(x_train), -1)
    x_test_2d = x_test.reshape(len(x_test), -1)

    lr_model = LinearRegression().fit(x_train_2d, y_train)
    lr_pred = lr_model.predict(x_test_2d)

    rf_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(
        x_train_2d, y_train
    )
    rf_pred = rf_model.predict(x_test_2d)

    lstm_model = build_stacked_lstm((LOOKBACK, len(FEATURE_COLUMNS)))
    lstm_model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )
    lstm_pred = lstm_model.predict(x_test, verbose=0).reshape(-1)

    print("\n--- Test Set Evaluation ---")
    metrics = [
        evaluate_predictions("Naive (Today=Tomorrow)", y_test, naive_test),
        evaluate_predictions("Linear Regression", y_test, lr_pred),
        evaluate_predictions("Random Forest", y_test, rf_pred),
        evaluate_predictions("Stacked LSTM", y_test, lstm_pred),
    ]

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = ARTIFACTS_DIR / "lstm_model.keras"
        scaler_path = ARTIFACTS_DIR / "scaler.joblib"
        lstm_model.save(model_path)
        joblib.dump(scaler, scaler_path)
        print(f"\nSaved artifacts to {ARTIFACTS_DIR.resolve()}")

    return {
        "metrics": metrics,
        "lstm_model": lstm_model,
        "scaler": scaler,
    }


if __name__ == "__main__":
    run_pipeline(save_artifacts=True)