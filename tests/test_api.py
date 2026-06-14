"""API tests. Run with: pytest

Uses FastAPI's TestClient, which calls the app in-process — no running server
needed. Covers the three required cases (health, valid prediction, invalid
payload) plus a batch check.
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

# A complete, valid customer payload (all 25 features).
VALID_CUSTOMER = {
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
    "last_visit_days_ago": 25,
}


def test_health():
    """GET /health returns ok."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_valid():
    """POST /predict on a valid customer returns a well-formed prediction."""
    resp = client.post("/predict", json=VALID_CUSTOMER)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["predicted_class"] in (0, 1)
    assert body["risk_level"] in ("low", "medium", "high")
    assert isinstance(body["risk_explanation"], str) and body["risk_explanation"]


def test_predict_invalid_payload():
    """A missing required field (recency_days) is rejected with 422."""
    bad = dict(VALID_CUSTOMER)
    del bad["recency_days"]
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422


def test_batch_predict():
    """POST /batch_predict returns one prediction per customer."""
    resp = client.post("/batch_predict", json={"customers": [VALID_CUSTOMER, VALID_CUSTOMER]})
    assert resp.status_code == 200
    preds = resp.json()["predictions"]
    assert len(preds) == 2
    assert all(p["risk_level"] in ("low", "medium", "high") for p in preds)
