from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator
from tensorflow.keras.models import load_model

MODEL_PATH = Path("artifacts/lstm_model.keras")
SCALER_PATH = Path("artifacts/scaler.joblib")
LOOKBACK = 60
MIN_REQUIRED_POINTS = 80
FEATURE_COLUMNS = [
    "Close",
    "MA5",
    "MA20",
    "Pct_Change",
    "Lag1",
    "Lag2",
    "Volume",
]


class PredictRequest(BaseModel):
    close: list[float] = Field(..., min_length=MIN_REQUIRED_POINTS)
    volume: list[float] = Field(..., min_length=MIN_REQUIRED_POINTS)

    @model_validator(mode="after")
    def validate_lengths_and_values(self):
        if len(self.close) != len(self.volume):
            raise ValueError("`close` and `volume` must have the same length.")
        if any(x <= 0 for x in self.close) or any(v < 0 for v in self.volume):
            raise ValueError("`close` must be positive and `volume` non-negative.")
        return self


class PredictResponse(BaseModel):
    predicted_next_close: float
    lookback_window: int
    input_length: int


def build_feature_window(close: list[float], volume: list[float], scaler) -> np.ndarray:
    df = pd.DataFrame({"Close": close, "Volume": volume})
    df["MA5"] = df["Close"].rolling(window=5).mean()
    df["MA20"] = df["Close"].rolling(window=20).mean()
    df["Pct_Change"] = df["Close"].pct_change()
    df["Lag1"] = df["Close"].shift(1)
    df["Lag2"] = df["Close"].shift(2)
    engineered = df[FEATURE_COLUMNS].dropna()

    if len(engineered) < LOOKBACK:
        raise ValueError(
            f"Need at least {LOOKBACK} valid engineered rows; got {len(engineered)}."
        )

    window = engineered.tail(LOOKBACK).values.astype(np.float32)
    scaled = scaler.transform(window).astype(np.float32)
    return scaled.reshape(1, LOOKBACK, len(FEATURE_COLUMNS))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "model") or app.state.model is None:
        if not MODEL_PATH.exists() or not SCALER_PATH.exists():
            raise RuntimeError(
                "Model artifacts not found. Run `python model_pipeline.py` first."
            )
        app.state.model = load_model(MODEL_PATH)
        app.state.scaler = joblib.load(SCALER_PATH)
    yield


app = FastAPI(title="Stock Market Prediction API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    model = getattr(app.state, "model", None)
    scaler = getattr(app.state, "scaler", None)
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")

    try:
        x_input = build_feature_window(payload.close, payload.volume, scaler)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pred = model.predict(x_input, verbose=0)
    predicted_value = float(np.asarray(pred).reshape(-1)[0])

    return PredictResponse(
        predicted_next_close=predicted_value,
        lookback_window=LOOKBACK,
        input_length=len(payload.close),
    )