# Data Cleaning & EDA Report

**Dataset source:** IBM Telco Customer Churn (public sample), https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

## Cleaning audit

```json
{
  "rows_in": 7043,
  "duplicates": 0,
  "missing_before": {},
  "total_charges_missing": 11,
  "rows_out": 7043,
  "missing_after": 0,
  "monthly_charges_iqr_outliers": 0
}
```

Decisions: duplicates dropped; TotalCharges coerced to numeric with blanks (new customers) filled per-row as MonthlyCharges × tenure to avoid leakage; outliers investigated via IQR but retained, because high charges are genuine fibre/premium plans, and tree/regularised models are robust to them.

## Key findings

- Overall churn is **26.54%** (1,869 of 7,043 customers).
- Churned customers have a median tenure of 10 months vs 38 for retained customers — churn is concentrated early in the lifecycle.
- Churned customers pay more on average ($74.44 vs $61.27/month), so price/value perception matters.
- Contract type is the single clearest structural split (see churn_by_Contract table): month-to-month customers churn far more than customers on 1–2 year terms.
- Electronic-check payers and customers without tech support / online security churn at materially higher rates (see outputs/*.csv). These are associations, not proven causes.

## Churn by contract

| Contract | customers | churned | churn_rate_pct |
|---|---|---|---|
| Month-to-month | 3875 | 1655 | 42.71 |
| One year | 1473 | 166 | 11.27 |
| Two year | 1695 | 48 | 2.83 |

## Churn by payment method

| PaymentMethod | customers | churned | churn_rate_pct |
|---|---|---|---|
| Bank transfer (automatic) | 1544 | 258 | 16.71 |
| Credit card (automatic) | 1522 | 232 | 15.24 |
| Electronic check | 2365 | 1071 | 45.29 |
| Mailed check | 1612 | 308 | 19.11 |

## Churn by tenure group

| tenure_group | customers | churned | churn_rate_pct |
|---|---|---|---|
| 0-12m | 2186 | 1037 | 47.44 |
| 13-24m | 1024 | 294 | 28.71 |
| 25-48m | 1594 | 325 | 20.39 |
| 49m+ | 2239 | 213 | 9.51 |

Charts: see `outputs/eda_*.png`.
