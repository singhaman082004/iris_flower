import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "iris_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "species_encoder.pkl")

FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

app = FastAPI(title="Iris Flower Classifier")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = None
encoder = None


def load_artifacts():
    global pipeline, encoder
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        raise FileNotFoundError(
            "Model files not found. Run `python train.py` after adding iris.csv."
        )
    pipeline = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)


@app.on_event("startup")
def startup():
    load_artifacts()


class FlowerMeasurements(BaseModel):
    sepal_length: float = Field(gt=0, le=20)
    sepal_width: float = Field(gt=0, le=20)
    petal_length: float = Field(gt=0, le=20)
    petal_width: float = Field(gt=0, le=20)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/species")
def list_species():
    if encoder is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return {"species": encoder.classes_.tolist()}


@app.post("/predict")
def predict_species(data: FlowerMeasurements):
    if pipeline is None or encoder is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    try:
        input_df = pd.DataFrame(
            [[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]],
            columns=FEATURE_COLUMNS,
        )
        prediction = pipeline.predict(input_df)[0]
        species = encoder.inverse_transform([prediction])[0]

        response = {"species": species}
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(input_df)[0]
            response["confidence"] = round(float(max(probabilities)), 4)
            response["probabilities"] = {
                name: round(float(prob), 4)
                for name, prob in zip(encoder.classes_, probabilities)
            }

        return response
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
