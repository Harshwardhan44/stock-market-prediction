from fastapi.testclient import TestClient
from api import app


def test_predict_valid():
    with TestClient(app) as client:
        payload = {
            "close": [150.0 + i * 0.5 for i in range(80)],
            "volume": [1000000.0 + i * 1000.0 for i in range(80)],
        }
        res = client.post("/predict", json=payload)
        assert res.status_code == 200
        body = res.json()
        assert "predicted_price" in body
        assert isinstance(body["predicted_price"], float)


def test_predict_invalid_length():
    with TestClient(app) as client:
        res = client.post("/predict", json={"close": [100.0, 102.5], "volume": [1000.0, 1200.0]})
        assert res.status_code == 422