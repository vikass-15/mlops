# mmm.py — FastAPI backend for Iris MLOps Project

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import joblib
import os
import numpy as np
from datetime import datetime

# ----------------------------------------------------------
# Paths
# ----------------------------------------------------------

MODEL_PATH = "models/model.pkl"
LOG_DIR = "logs"
PRED_LOG = os.path.join(LOG_DIR, "predictions.log")

# Ensure the log directory exists
os.makedirs(LOG_DIR, exist_ok=True)


# ----------------------------------------------------------
# Load Model
# ----------------------------------------------------------

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError("Model not found. Train it first using train_mlflow.py")
    return joblib.load(MODEL_PATH)


model = load_model()


# ----------------------------------------------------------
# FastAPI App
# ----------------------------------------------------------

app = FastAPI()


# Input schema
class IrisInput(BaseModel):
    features: list   # [sl, sw, pl, pw]


@app.get("/")
def home():
    return {"message": "API Running"}


# ----------------------------------------------------------
# Prediction Endpoint
# ----------------------------------------------------------

@app.post("/predict")
def predict(data: IrisInput):

    # Convert to numpy
    arr = np.array(data.features).reshape(1, -1)

    # Model prediction (returns label string)
    pred = model.predict(arr)[0]  # example: "setosa"

    # Log prediction safely, no list indexing error
    with open(PRED_LOG, "a") as f:
        f.write(f"{datetime.utcnow().isoformat()},{data.features},{pred}\n")

    return {"prediction": pred}


# ----------------------------------------------------------
# Run Server
# ----------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("mmm:app", host="0.0.0.0", port=8000, reload=True)
