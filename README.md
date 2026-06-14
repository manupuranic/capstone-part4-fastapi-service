# Part 4 — FastAPI Churn Scoring Service

## Overview

An internal API that returns 60-day churn risk for D2C customers, so the retention
team and CRM can target outreach. It loads the trained model from Part 3
(`model/model.pkl` — a scikit-learn pipeline of preprocessing + Logistic
Regression) and exposes three endpoints. No database, no auth, no external
services — just a clean, runnable scoring service.

## Repository structure

```
README.md            This file
requirements.txt     Python dependencies
monitoring_plan.md   Drift, prediction, outcome, error, and retraining monitoring
responsible_use.md   How the retention team should and should not use the output
app/
  main.py            FastAPI app: /health, /predict, /batch_predict
  schemas.py         Pydantic request/response models (25 input features)
  predictor.py       Model loading, scoring, risk-level and explanation logic
model/
  model.pkl          The Part 3 model (copied in so this repo runs standalone)
tests/
  test_api.py        4 tests: health, valid predict, invalid payload, batch
conftest.py          Lets pytest import the `app` package from this folder
```

## Setup

Use a virtual environment so these dependencies stay isolated. Run all commands
from the `part4-fastapi/` folder.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> The model was trained with `scikit-learn==1.7.0`, which is pinned in
> `requirements.txt`. Pickled scikit-learn models are version-bound, so a
> different version will fail to load `model.pkl`. Install exactly what's pinned.

## How to run

From the `part4-fastapi/` folder, with the venv active:

```bash
uvicorn app.main:app --reload
```

The API serves at `http://127.0.0.1:8000`. Interactive docs at
`http://127.0.0.1:8000/docs`.

## Endpoints

| Method | Path             | Purpose                          |
|--------|------------------|----------------------------------|
| GET    | `/health`        | Liveness check                   |
| POST   | `/predict`       | Score one customer               |
| POST   | `/batch_predict` | Score a list of customers        |

Every prediction returns:

- `churn_probability` — probability of churn in the next 60 days (0–1)
- `predicted_class` — 1 = churn, 0 = stay (threshold 0.45, from Part 3)
- `risk_level` — `high` (>=0.70), `medium` (>=0.45), `low` (<0.45)
- `risk_explanation` — plain-language reason from simple business rules

### GET /health

Response:

```json
{"status": "ok"}
```

### POST /predict

Sample request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "city_tier": "Tier 1",
    "age_group": "25-34",
    "acquisition_channel": "Instagram",
    "loyalty_tier": "Silver",
    "preferred_category": "Skin Care",
    "marketing_consent": "Yes",
    "recency_days": 120,
    "frequency_180d": 1,
    "monetary_180d": 650.0,
    "return_rate_180d": 0.0,
    "avg_discount_pct_180d": 0.2,
    "avg_rating_180d": 3.0,
    "category_diversity_180d": 1,
    "ticket_count_90d": 1,
    "negative_ticket_rate_90d": 1.0,
    "avg_resolution_hours_90d": 12.0,
    "days_since_signup": 400,
    "sessions_30d": 1,
    "product_views_30d": 3,
    "cart_adds_30d": 0,
    "wishlist_adds_30d": 0,
    "abandoned_carts_30d": 0,
    "email_opens_30d": 1,
    "campaign_clicks_30d": 0,
    "last_visit_days_ago": 25
  }'
```

Sample response (actual output from the saved model):

```json
{
  "churn_probability": 0.8552,
  "predicted_class": 1,
  "risk_level": "high",
  "risk_explanation": "Elevated churn risk driven by: 120 days since last order; few orders in the last 180 days; low web activity in the last 30 days; recent negative support tickets."
}
```

### POST /batch_predict

Request: a list of customer objects (same fields as `/predict`).

```json
{ "customers": [ { "city_tier": "Tier 1", "...": "..." }, { "city_tier": "Tier 2", "...": "..." } ] }
```

Response: one prediction per customer, in order.

```json
{ "predictions": [ { "churn_probability": 0.8552, "predicted_class": 1, "risk_level": "high", "risk_explanation": "..." } ] }
```

## Input validation

All input is validated by Pydantic (`app/schemas.py`). Counts and rates have range
checks (e.g. `recency_days >= 0`, `return_rate_180d` in 0–1). A missing or
out-of-range field returns HTTP **422** with a description of what failed.

## Running the tests

From the `part4-fastapi/` folder (with the venv active):

```bash
pytest
```

Covers: `/health`, a valid prediction, an invalid payload (missing field -> 422),
and a batch request. `conftest.py` puts this folder on the path so `pytest` finds
the `app` package — run it from here, not from a subfolder.

## Model / data notes

- The model is the Part 3 pipeline; it expects the same 25 raw feature columns from
  `rfm_modeling_snapshot.csv` and does its own imputation, encoding, and scaling.
- Decision threshold 0.45 is from Part 3 (chosen on validation to favour recall).
- Test performance (Part 3): recall 0.83, precision 0.79, ROC-AUC 0.88.
- `risk_explanation` is a readable heuristic, not the model's exact internals — see
  `responsible_use.md`.

## Reproducibility

The model file is committed in `model/model.pkl`, so the API runs without retraining.
To rebuild it from scratch, run the Part 3 notebook and copy its `model.pkl` here.
