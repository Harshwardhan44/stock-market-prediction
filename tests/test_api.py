import pytest
import numpy as np
from fastapi.testclient import TestClient
import api


class DummyScaler:
    def transform(self, arr):
        return np.zeros_like(arr, dtype=np.float32)


class DummyModel:
    def predict(self, x_input, verbose=0):
        return np.array([[185.42]], dtype=np.float32)


def test_health_and_predict_with_mocked_artifacts(monkeypatch):
    monkeypatch.setattr(api, "load_model", lambda path: DummyModel())
    monkeypatch.setattr(api.joblib, "load", lambda path: DummyScaler())
    api.app.state.model = None
    api.app.state.scaler = None

    with TestClient(api.app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}

        closes = [150.0 + i * 0.5 for i in range(90)]
        volumes = [1_000_000.0 + i * 1000.0 for i in range(90)]
        pred_resp = client.post(
            "/predict", json={"close": closes, "volume": volumes}
        )
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert body["predicted_next_close"] == pytest.approx(185.42, abs=1e-4)
        assert body["lookback_window"] == 60
        assert body["input_length"] == 90


def test_predict_rejects_short_series():
    api.app.state.model = DummyModel()
    api.app.state.scaler = DummyScaler()

    with TestClient(api.app) as client:
        resp = client.post(
            "/predict",
            json={"close": [100.0] * 30, "volume": [500_000.0] * 30},
        )
        assert resp.status_code == 422