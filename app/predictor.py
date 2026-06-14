"""Model loading and churn scoring logic.

The model is the Part 3 pipeline (preprocessing + Logistic Regression), saved as
model/model.pkl. We load it once at import so every request reuses the same
object instead of reading the file each time.

The decision threshold (0.45) is the one chosen in Part 3: it sits below 0.5 to
favour recall, because missing a churner costs more than a wasted retention touch.
"""

from pathlib import Path

import joblib
import pandas as pd

# 0.45 comes from Part 3 threshold tuning (F1-max on validation).
THRESHOLD = 0.45

# Column order the pipeline was trained on. Building the DataFrame with these
# exact names lets the ColumnTransformer find each feature.
FEATURE_COLUMNS = [
    "city_tier", "age_group", "acquisition_channel", "loyalty_tier",
    "preferred_category", "marketing_consent", "recency_days", "frequency_180d",
    "monetary_180d", "return_rate_180d", "avg_discount_pct_180d", "avg_rating_180d",
    "category_diversity_180d", "ticket_count_90d", "negative_ticket_rate_90d",
    "avg_resolution_hours_90d", "days_since_signup", "sessions_30d",
    "product_views_30d", "cart_adds_30d", "wishlist_adds_30d", "abandoned_carts_30d",
    "email_opens_30d", "campaign_clicks_30d", "last_visit_days_ago",
]

_MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "model.pkl"
model = joblib.load(_MODEL_PATH)


def _risk_level(prob: float) -> str:
    """Bucket the probability for quick human reading."""
    if prob >= 0.70:
        return "high"
    if prob >= THRESHOLD:
        return "medium"
    return "low"


def _risk_explanation(features: dict, prob: float) -> str:
    """Plain-language reason for the score, from simple business rules.

    This is NOT the model's exact internal reasoning — it is a readable summary
    built from the features that drove churn most in Part 3 (recency dominates,
    then frequency, support tickets, returns, web activity). It gives the
    retention team a 'why' without exposing model internals.
    """
    reasons = []

    if features["recency_days"] > 90:
        reasons.append(f"{features['recency_days']} days since last order")
    if features["frequency_180d"] <= 1:
        reasons.append("few orders in the last 180 days")
    if features["sessions_30d"] <= 2:
        reasons.append("low web activity in the last 30 days")
    if features["ticket_count_90d"] > 0 and features["negative_ticket_rate_90d"] >= 0.5:
        reasons.append("recent negative support tickets")
    if features["return_rate_180d"] >= 0.3:
        reasons.append("high return rate")

    if not reasons:
        return "Recent ordering and activity look healthy; no major churn signals."

    drivers = "; ".join(reasons)
    if prob >= THRESHOLD:
        return f"Elevated churn risk driven by: {drivers}."
    return f"Some churn signals present ({drivers}), but overall risk is low."


def predict_one(features: dict) -> dict:
    """Score a single customer. `features` is a plain dict of the 25 columns."""
    row = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    prob = float(model.predict_proba(row)[0, 1])
    predicted_class = int(prob >= THRESHOLD)
    return {
        "churn_probability": round(prob, 4),
        "predicted_class": predicted_class,
        "risk_level": _risk_level(prob),
        "risk_explanation": _risk_explanation(features, prob),
    }
