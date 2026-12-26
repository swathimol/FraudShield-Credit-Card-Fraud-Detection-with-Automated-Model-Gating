import json
from functools import lru_cache
from pathlib import Path
import joblib, pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.data import FEATURES

app = FastAPI(title="Fraud Detection API")

class Transaction(BaseModel):
    V: list[float] = Field(min_length=28, max_length=28)
    Amount: float = Field(ge=0)

@lru_cache
def load():
    d = Path("models/production")
    return joblib.load(d / "model.joblib"), json.loads((d / "meta.json").read_text())

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(t: Transaction):
    model, meta = load()
    X = pd.DataFrame([t.V + [t.Amount]], columns=FEATURES)
    p = float(model.predict_proba(X)[0, 1])
    return {"fraud_probability": p, "is_fraud": p >= meta["threshold"]}
