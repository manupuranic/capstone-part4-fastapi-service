# Monitoring Plan — Churn Scoring API

This service serves the Part 3 churn model (preprocessing + Logistic Regression,
threshold 0.45). The model leans heavily on `recency_days`, so monitoring is
built around the things that would actually break *this* model, not generic
uptime checks.

## 1. Data drift (model inputs)

Compare the live request features against the training snapshot
(`rfm_modeling_snapshot.csv`, snapshot 2025-09-30).

- **Watch first:** `recency_days`, `frequency_180d`, `monetary_180d` — these drive
  the score most, so drift here moves predictions the most.
- **Also watch:** the categorical mixes (`city_tier`, `acquisition_channel`,
  `preferred_category`, `loyalty_tier`) and the 30-day web activity columns.
- **How:** weekly, compare live feature distributions to the training distribution
  (e.g. PSI or a KS test per numeric feature; share-per-category for categoricals).
- **Alert:** PSI > 0.2 on any top-3 feature, or a new category value appearing
  (the pipeline ignores unknowns, so this can silently degrade scores).

## 2. Prediction distribution

- Training base churn rate is ~47%. Track the **share of requests scored churn**
  (predicted_class = 1) per day and the average `churn_probability`.
- **Alert:** flagged share drifts far from the ~47% range (e.g. < 30% or > 65%)
  for several days, or the probability distribution collapses toward 0 or 1.
- This catches upstream data problems (e.g. a feed sending stale `recency_days`)
  before they reach the retention team.

## 3. Business outcomes (does acting on the score help?)

- Once each 60-day window closes, join predictions back to actual churn and
  recompute **recall and precision**, compared to the test baseline (recall 0.83,
  precision 0.79 at threshold 0.45).
- Run a **holdout control:** leave a small random group of high-risk customers
  uncontacted and compare their retention to the contacted group. If contacted
  customers don't retain better, the model (or the retention action) isn't working.
- Track **retention cost vs saved revenue** so the team knows the spend is paying off.

## 4. API errors and health

- `GET /health` polled by the CRM / uptime monitor.
- Log and alert on **4xx rates** (mostly 422 validation failures — a spike means
  the CRM is sending a malformed or changed payload) and **5xx rates** (model or
  server failure).
- Track **latency** per request; a sudden rise can mean the model file or a
  dependency changed.

## 5. Retraining triggers

Retrain when any of these fire:

- Recall drops more than ~5 points below the 0.83 baseline on a closed window.
- Sustained input drift (Section 1 alert persists for 2+ weeks).
- Prediction-share alert (Section 2) that isn't explained by a known campaign.
- A fixed cadence regardless of alerts — e.g. **quarterly** — because buying
  behaviour and the recency–churn relationship shift over time.

After retraining, re-run the Part 3 evaluation, re-tune the threshold, and swap
`model/model.pkl`. Version the model file so a bad model can be rolled back.
