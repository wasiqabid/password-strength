import os
import pickle
import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
H5_PATH = os.path.join(BASE_DIR, "password_model.h5")
PKL_PATH = os.path.join(BASE_DIR, "password_model.pkl")
INDEX_PATH = os.path.join(BASE_DIR, "index.html")

app = FastAPI(title="AI Password Strength Checker API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CompatibleDense(tf.keras.layers.Dense):
    """Ensures Keras 3.13+ saved Dense configs (with quantization_config) load cleanly across Keras 3 versions."""
    def __init__(self, *args, quantization_config=None, **kwargs):
        super().__init__(*args, **kwargs)


# Load Keras (.h5) model
keras_model = tf.keras.models.load_model(
    H5_PATH,
    custom_objects={"Dense": CompatibleDense},
    compile=False,
)

# Load Scikit-Learn (.pkl) model
with open(PKL_PATH, "rb") as f:
    pkl_model = pickle.load(f)

FEATURE_COLUMNS = ["length", "uppercase", "lowercase", "digits", "special"]
LABELS = {0: "Weak", 1: "Medium", 2: "Strong"}


class PasswordRequest(BaseModel):
    password: str


def extract_features(password: str) -> pd.DataFrame:
    """Extracts the 5 features expected by both models in exact training order."""
    features = [[
        len(password),
        sum(1 for c in password if c.isupper()),
        sum(1 for c in password if c.islower()),
        sum(1 for c in password if c.isdigit()),
        sum(1 for c in password if not c.isalnum()),
    ]]
    return pd.DataFrame(features, columns=FEATURE_COLUMNS)


@app.get("/")
def serve_frontend():
    return FileResponse(INDEX_PATH)


@app.get("/health")
def health_check():
    return {"status": "ok", "models_loaded": ["password_model.h5", "password_model.pkl"]}


@app.post("/predict")
def predict_strength(data: PasswordRequest):
    if not data.password:
        raise HTTPException(status_code=400, detail="Password cannot be empty")

    df = extract_features(data.password)
    x_array = df.values.astype(np.float32)

    # 1. Neural Network (.h5) prediction
    h5_probs = keras_model.predict(x_array, verbose=0)[0]
    h5_class = int(np.argmax(h5_probs))
    h5_confidence = float(np.max(h5_probs)) * 100

    # 2. Decision Tree (.pkl) prediction
    pkl_class = int(pkl_model.predict(df)[0])
    pkl_probs = pkl_model.predict_proba(df)[0]
    pkl_confidence = float(np.max(pkl_probs)) * 100

    row = df.iloc[0]
    return {
        "features": {
            "length": int(row["length"]),
            "uppercase": int(row["uppercase"]),
            "lowercase": int(row["lowercase"]),
            "digits": int(row["digits"]),
            "special": int(row["special"]),
        },
        "h5_model": {
            "label": LABELS.get(h5_class, "Unknown"),
            "confidence": round(h5_confidence, 1),
            "probabilities": {
                "Weak": round(float(h5_probs[0]) * 100, 1),
                "Medium": round(float(h5_probs[1]) * 100, 1),
                "Strong": round(float(h5_probs[2]) * 100, 1),
            },
        },
        "pkl_model": {
            "label": LABELS.get(pkl_class, "Unknown"),
            "confidence": round(pkl_confidence, 1),
            "probabilities": {
                "Weak": round(float(pkl_probs[0]) * 100, 1),
                "Medium": round(float(pkl_probs[1]) * 100, 1),
                "Strong": round(float(pkl_probs[2]) * 100, 1),
            },
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
