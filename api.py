from functools import lru_cache
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pipeline import Predictor, CHECKPOINT

app = FastAPI(title="MotionLab", version="0.1")
get_predictor = lru_cache(maxsize=1)(Predictor)


class Window(BaseModel):
    samples: list[list[float]] = Field(min_length=128, max_length=128)
    condition: Literal["complete", "missing_acc", "missing_gyro"] = "complete"


@app.get("/health")
def health():
    return {"checkpoint_present": CHECKPOINT.is_file()}


@app.post("/predict")
def predict(window: Window):
    if not CHECKPOINT.is_file():
        raise HTTPException(503, "Place your trained har_models.pt in models/")
    predictor = get_predictor()
    try:
        return predictor.predict(window.samples, window.condition)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
