"""FastAPI churn scoring service.

Internal API a CRM can call to get churn risk for a customer. Loads the Part 3
model and exposes three endpoints:

    GET  /health         liveness check
    POST /predict        score one customer
    POST /batch_predict  score many customers

Run locally:
    uvicorn app.main:app --reload
"""

from fastapi import FastAPI

from app.predictor import predict_one
from app.schemas import (
    BatchRequest,
    BatchResponse,
    CustomerFeatures,
    PredictionResponse,
)

app = FastAPI(
    title="D2C Churn Scoring API",
    description="Returns 60-day churn risk for customers, for retention targeting.",
    version="1.0.0",
)


@app.get("/health")
def health():
    """Simple liveness check for the CRM / monitoring."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    """Score a single customer. Pydantic validates the body before we get here."""
    return predict_one(customer.model_dump())


@app.post("/batch_predict", response_model=BatchResponse)
def batch_predict(request: BatchRequest):
    """Score a list of customers; returns one prediction per customer, in order."""
    predictions = [predict_one(c.model_dump()) for c in request.customers]
    return {"predictions": predictions}
