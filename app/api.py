from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.inference import get_model_path, load_model, predict

state = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the trained model once when the API starts
    state["model"] = load_model()
    yield
    state["model"] = None


app = FastAPI(title="ML Model API", version="1.0.0", lifespan=lifespan)


class Features(BaseModel):
    x1: float
    x2: float


class Prediction(BaseModel):
    prediction: int
    probability: float


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": state["model"] is not None,
        "model_path": str(get_model_path()),
    }


@app.post("/predict", response_model=Prediction)
def predict_endpoint(features: Features):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return predict(state["model"], features.x1, features.x2)
