import pytest
from fastapi.testclient import TestClient

from app.api import app


@pytest.fixture
def client(trained, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(trained / "model.joblib"))
    with TestClient(app) as c:  # "with" runs the startup that loads the model
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict(client):
    r = client.post("/predict", json={"x1": 2.0, "x2": 1.5})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] == 1  # x1 + x2 > 0 -> class 1
    assert 0.5 < body["probability"] <= 1.0

    r = client.post("/predict", json={"x1": -2.0, "x2": -1.5})
    assert r.json()["prediction"] == 0


def test_predict_invalid_input(client):
    r = client.post("/predict", json={"x1": "abc"})
    assert r.status_code == 422


def test_health_without_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json={"x1": 1, "x2": 1}).status_code == 503
