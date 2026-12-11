# Dashboard Layout Guide — Customer Churn Analytics (Power BI)

Three pages, 16:9 canvas, dark theme (`theme.json`). Add slicers for
**Contract**, **Internet Service** and **Risk Band** on every page so the
whole report filters interactively.

## Page 1 — Executive Overview

Top row, five KPI cards:
1. Total Customers
2. Churn Rate % (format as percentage, 2 decimals)
3. Retained Customers
4. High Risk Customers
5. Revenue at Risk (High Risk) (currency format)

Below the cards:
- **Donut chart** — Churned vs Retained (values: Churned Customers,
  Retained Customers).
- **Clustered bar chart** — Churn Rate % by Contract
  (expect: Month-to-month 42.71%, One year 11.27%, Two year 2.83%).
- **Clustered bar chart** — Churn Rate % by Payment Method
  (expect Electronic check highest at 45.29%).
- **Line/column chart** — Churn Rate % by Tenure Group
  (sort by Tenure Group; expect 47.44% for 0–12m falling to 9.51% for 49m+).

## Page 2 — Risk & Revenue

- **Stacked bar chart** — customers by Segment (Risk Band × Value Segment).
- **Treemap** — Revenue at Risk by Contract.
- **Scatter chart** — Tenure (months) vs Monthly Charges, coloured by
  Risk Band, size = Expected Revenue at Risk.
- **Table (retention queue)** — Customer ID, Tenure, Contract,
  Monthly Charges, Churn Probability, Risk Band; filter Risk Band = High,
  sort by Churn Probability descending. This is the call list for the
  retention team (528 customers).

## Page 3 — Customer Insights

- **Bar chart** — Churn Rate % by Internet Service
  (Fibre optic 41.89%, DSL 18.96%, No internet 7.40%).
- **Bar chart** — Churn Rate % by Tech Support and Online Security.
- **Matrix** — Contract (rows) × Tenure Group (columns) with Churn Rate %
  and conditional formatting (red = high churn).
- **Card row** — Avg Monthly Charges, Avg Tenure, Avg Churn Probability.

## Insights to write on the report (text boxes)

- Month-to-month customers churn ~15× more than two-year customers —
  contract migration is the biggest retention lever.
- Churn concentrates in the first 12 months (47.44%) — onboarding matters.
- Electronic-check payers churn most — autopay migration is a quick win.
- 528 high-risk customers represent $44,266/month; prioritise outreach by
  churn probability × monthly charges.
