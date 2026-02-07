from fastapi.testclient import TestClient
import numpy as np

from src.api.app import app


def test_health_endpoint():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_endpoint_without_mlflow():
    # Mock the global "model" in the FastAPI module to avoid MLflow dependency
    import src.api.app as api_module

    class DummyModel:
        def predict(self, x):
            # Always return class 0
            return np.array([0])

    api_module.model = DummyModel()

    client = TestClient(app)
    payload = {"features": [5.1, 3.5, 1.4, 0.2]}
    r = client.post("/predict", json=payload)

    assert r.status_code == 200
    assert r.json()["prediction"] == 0
