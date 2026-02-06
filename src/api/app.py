import os
import mlflow
import mlflow.pyfunc
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

# Important: point to MLflow server (same as training)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

MODEL_NAME = "iris-classifier"
MODEL_URI = f"models:/{MODEL_NAME}/1"  # version 1 (stable for demo)

app = FastAPI(title="Iris Classifier API")

model = None


class PredictRequest(BaseModel):
    # Iris has 4 features
    features: list[float]


@app.on_event("startup")
def load_model():
    global model
    model = mlflow.pyfunc.load_model(MODEL_URI)


@app.get("/health")
def health():
    return {"status": "ok", "model_uri": MODEL_URI}


@app.post("/predict")
def predict(req: PredictRequest):
    x = np.array(req.features, dtype=float).reshape(1, -1)
    preds = model.predict(x)
    return {"prediction": int(preds[0])}
