"""Pydantic models for request validation and response shape.

The churn model is a scikit-learn Pipeline that expects the same 25 raw feature
columns it was trained on (Part 3). The pipeline does its own imputation,
one-hot encoding, and scaling, so the API just has to pass clean, typed values
through. Each field below mirrors one column in rfm_modeling_snapshot.csv.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """One customer's features at snapshot time (the model's input row)."""

    # --- categorical profile ---
    city_tier: str
    age_group: str
    acquisition_channel: str
    # loyalty_tier is null for customers not enrolled; the pipeline fills it.
    loyalty_tier: Optional[str] = None
    preferred_category: str
    marketing_consent: str

    # --- RFM core ---
    recency_days: int = Field(ge=0)
    frequency_180d: int = Field(ge=0)
    monetary_180d: float = Field(ge=0)

    # --- behaviour (180-day window) ---
    return_rate_180d: float = Field(ge=0, le=1)
    avg_discount_pct_180d: float = Field(ge=0, le=1)
    avg_rating_180d: float = Field(ge=0, le=5)
    category_diversity_180d: int = Field(ge=0)

    # --- support (90-day window) ---
    ticket_count_90d: int = Field(ge=0)
    negative_ticket_rate_90d: float = Field(ge=0, le=1)
    avg_resolution_hours_90d: float = Field(ge=0)

    # --- tenure ---
    days_since_signup: int = Field(ge=0)

    # --- web activity (30-day window) ---
    sessions_30d: int = Field(ge=0)
    product_views_30d: int = Field(ge=0)
    cart_adds_30d: int = Field(ge=0)
    wishlist_adds_30d: int = Field(ge=0)
    abandoned_carts_30d: int = Field(ge=0)
    email_opens_30d: int = Field(ge=0)
    campaign_clicks_30d: int = Field(ge=0)
    last_visit_days_ago: int = Field(ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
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
        }
    }


class BatchRequest(BaseModel):
    """Wrapper for scoring many customers in one call."""

    customers: List[CustomerFeatures]


class PredictionResponse(BaseModel):
    """What /predict and each item of /batch_predict return."""

    churn_probability: float
    predicted_class: int
    risk_level: str
    risk_explanation: str


class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]
