import os
from pathlib import Path

import joblib
import pandas as pd

DEFAULT_MODEL_PATH = "artifacts/model.joblib"


def get_model_path() -> Path:
    """Model path can be overridden with the MODEL_PATH environment variable."""
    return Path(os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))


def load_model(path=None):
    """Load the trained model, or return None if no model file exists."""
    path = Path(path) if path else get_model_path()
    if not path.exists():
        return None
    return joblib.load(path)


def predict(model, x1: float, x2: float) -> dict:
    """Return the predicted class and the probability for class 1."""
    X = pd.DataFrame({"x1": [x1], "x2": [x2]})
    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0][1])
    return {"prediction": prediction, "probability": probability}
