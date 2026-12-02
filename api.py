from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from tensorflow.keras.models import load_model
from model_pipeline import inverse_transform_close

FEATURE_COLS = ["Close", "MA5", "MA20", "Pct_Change", "Lag1", "Lag2", "Volume"]
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model("artifacts/lstm_model.keras")
    state["scaler"] = joblib.load("artifacts/scaler.joblib")
    yield
    state.clear()


app = FastAPI(title="Stock Prediction API", lifespan=lifespan)


class PredictRequest(BaseModel):
    close: list[float] = Field(..., min_length=80)
    volume: list[float] = Field(..., min_length=80)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    if "model" not in state or "scaler" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if len(req.close) != len(req.volume):
        raise HTTPException(status_code=422, detail="close and volume must have the same length")
    df = pd.DataFrame({"Close": req.close, "Volume": req.volume})
    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["Pct_Change"] = df["Close"].pct_change()
    df["Lag1"] = df["Close"].shift(1)
    df["Lag2"] = df["Close"].shift(2)
    window = df[FEATURE_COLS].dropna().tail(60)
    scaled = state["scaler"].transform(window).reshape(1, 60, len(FEATURE_COLS))
    pred_scaled = state["model"].predict(scaled, verbose=0)
    pred = float(inverse_transform_close(state["scaler"], pred_scaled, len(FEATURE_COLS))[0])
    return {"predicted_price": round(pred, 2)}