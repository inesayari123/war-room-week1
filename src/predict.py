import pickle
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "artifacts" / "model.pkl"


def load_model():
    """Load the trained model from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run python -m src.train first."
        )

    with open(MODEL_PATH, "rb") as model_file:
        model = pickle.load(model_file)

    return model


def predict(model, features):
    """Generate a prediction from the eight California Housing features."""
    input_data = pd.DataFrame([features])
    prediction = model.predict(input_data)

    return float(prediction[0])
