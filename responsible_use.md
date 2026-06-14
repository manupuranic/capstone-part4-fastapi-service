# Responsible Use — Churn Scoring API

This API returns a churn **probability**, a class, a risk level, and a short
explanation. It is a prioritisation aid for the retention team — not an automated
decision system. The notes below are specific to churn targeting, where the main
risks are wasted margin and unfair treatment.

## What the output is

- `churn_probability` — the model's estimate that a customer makes no purchase in
  the next 60 days. It is a *behavioural prediction based on past customers*, not
  a fact about this customer.
- `risk_explanation` — a plain-language summary built from simple business rules
  (recency, order frequency, support tickets, returns, web activity). It is meant
  to be readable, **not** the model's exact internal reasoning.

## How the retention team SHOULD use it

- Use it to **rank** who to look at first when retention budget is limited.
- Pair it with customer value: a high-risk, high-value customer deserves more
  attention than a high-risk, low-value one (the model does not know value).
- Keep a **human in the loop** for anything beyond a routine retention touch,
  especially for the top customer tier.
- Treat the explanation as a starting point for a conversation, not a verdict.

## How it should NOT be used

- **Do not auto-send discounts to everyone flagged high.** The model leans on
  recency, so it over-flags customers who are simply between orders. Blanket
  discounts erode margin and train customers to wait for offers — the exact
  problem the business is trying to avoid.
- **Do not deny service, change pricing, or make any irreversible decision** based
  on the score.
- **Do not treat a low score as "safe to ignore."** The model misses *silent
  churners* — recent, high-spending customers who leave with no visible warning
  (see Part 3 error analysis). Low risk means "no visible signal", not "will stay".
- **Do not use the score as a judgement of a customer's worth.** It predicts
  behaviour, nothing more.

## Fairness

`age_group` and `city_tier` are model inputs. When allocating retention budget,
review that spend is not being systematically withheld from a demographic. The
model ranks risk; people decide who to retain and how — own that decision.

## Transparency

If a customer is contacted because of this score, the team should be able to
explain the reason in plain terms (the `risk_explanation` gives the gist). Do not
present the probability as a precise or guaranteed number to customers.
