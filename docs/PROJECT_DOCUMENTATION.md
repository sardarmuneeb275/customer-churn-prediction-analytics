# Project Documentation — Customer Churn Prediction & AI-Powered Customer Analytics System

## 1. Overview

A telecommunications company is losing customers and wants to know **why**
customers cancel and **which** customers are most likely to leave next. This
project delivers an end-to-end data science and AI solution: data cleaning,
exploratory analysis, three compared machine-learning models, SHAP-based
explainability, a prediction interface, SQL analysis, an interactive Plotly
business-intelligence dashboard, and evidence-backed retention recommendations.

**Status: working prototype, not production-ready** (see §10).

## 2. Dataset

- **Source:** IBM Telco Customer Churn public sample dataset (7,043 customers,
  21 columns), downloaded at runtime from IBM's GitHub repository:
  `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- If that source is unreachable, the pipeline generates a clearly labelled
  synthetic dataset instead (`data/telco_customer_churn_SYNTHETIC.csv`).
  The results in this documentation come from the real IBM data.
- Key fields: `customerID`, `gender`, `SeniorCitizen`, `tenure`, `Contract`,
  `MonthlyCharges`, `TotalCharges`, `InternetService`, `PaymentMethod`,
  `TechSupport`, `OnlineSecurity`, `PaperlessBilling`, `Churn` (target).

## 3. Data cleaning decisions

| Issue found | Decision | Reason |
|---|---|---|
| `TotalCharges` stored as text with 11 blanks | Coerced to numeric; blanks filled per-row as `MonthlyCharges × tenure` | Blanks are brand-new customers; per-row fill uses no statistics from other rows, so it cannot leak |
| Duplicates | Checked — none found | — |
| Missing values elsewhere | None after the `TotalCharges` fix | — |
| Outliers in `MonthlyCharges` (IQR rule) | Investigated, **retained** | High charges are genuine fibre/premium plans; deleting them would remove exactly the customers the business cares about |

## 4. Exploratory data analysis — key findings

All figures below were computed from the dataset by the pipeline
(`outputs/run_summary.json`, `reports/eda_report.md`).

- **Overall churn: 26.54%** (1,869 of 7,043 customers).
- **Contract type is the clearest structural split:** month-to-month 42.71%
  churn vs one-year 11.27% vs two-year 2.83%.
- **Payment method:** electronic check 45.29% vs automatic bank transfer
  16.71% and automatic credit card 15.24%.
- **Tenure:** customers in their first 12 months churn at 47.44%, versus
  9.51% after 49 months. Median tenure is 10 months for churners and
  38 months for retained customers — churn concentrates early.
- **Internet service:** fibre optic 41.89% vs DSL 18.96% vs no internet 7.40%.
- **Charges:** churners pay more on average ($74.44/month vs $61.27),
  suggesting a price/value-perception effect.
- **Support add-ons:** customers without tech support churn at 41.64%.

> These are associations observed in a static snapshot. They do not, by
> themselves, prove that changing any one factor will cause churn to fall.

## 5. Feature engineering

Row-wise features (safe to apply identically at prediction time):

- `tenure_group` — 0–12m / 13–24m / 25–48m / 49m+
- `avg_monthly_spend` — `TotalCharges / max(tenure, 1)`
- `services_count` — number of add-on services subscribed
- `has_security_or_support` — OnlineSecurity or TechSupport = Yes
- `is_month_to_month` — contract flag
- `charges_per_service` — `MonthlyCharges / (services_count + 1)`

## 6. Modelling

- **Split:** stratified 80/20 (5,634 train / 1,409 test), fixed random seed.
- **No data leakage:** imputation, scaling and one-hot encoding live inside
  the scikit-learn `Pipeline` and are fitted on training folds only.
- **Class imbalance:** `class_weight="balanced"` during training.
- **Tuning:** `RandomizedSearchCV`, 3-fold cross-validation, ROC-AUC scoring.
- **Models compared:** Logistic Regression, Decision Tree, Random Forest.

### Actual test-set results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression (selected)** | 0.7395 | 0.5060 | 0.7888 | 0.6165 | **0.8416** |
| Random Forest | 0.7743 | 0.5588 | 0.7112 | 0.6259 | 0.8394 |
| Decision Tree | 0.7573 | 0.5303 | 0.7487 | 0.6208 | 0.8331 |

Confusion matrices and ROC curves are generated into `outputs/` by the pipeline.

### Why Logistic Regression was selected

It achieved the highest ROC-AUC (ranking quality, independent of threshold)
and the highest recall (0.7888). For a retention team working a prioritised
queue, missing a customer who is about to churn usually costs more than a
false alarm, so recall and ranking quality matter most. Random Forest is a
reasonable alternative if outreach capacity is very limited, because its
precision and F1 are higher.

### Probability calibration

Class weighting inflates raw probabilities (mean predicted probability was
0.413 against a 0.265 base rate). The selected model is therefore
sigmoid-calibrated (Platt scaling, 3-fold CV on the training set). After
calibration: test ROC-AUC **0.8417**, mean predicted probability **0.268**
vs a 0.265 base rate — probabilities are now meaningful for risk bands and
expected-revenue estimates. The calibrated model flags **528 high-risk
customers** (probability ≥ 0.70) representing **$44,266/month** of revenue
at risk.

## 7. Explainability (SHAP)

SHAP (`LinearExplainer` for the selected model) ranks the features the model
relies on most: monthly charges, tenure, fibre-optic service, services count,
and DSL service. The summary plot is generated as `outputs/shap_summary.png`
and the full ranking as `outputs/feature_importance.csv`.

**Important:** SHAP explains what the *model* uses. It does not establish
what *causes* churn, and it should not be quoted as causal evidence.

## 8. Prediction interface

Two interfaces share the same `predict()` function (`src/predict.py`):

```bash
python src/predict.py            # CLI demo
streamlit run app.py             # web UI
```

Each prediction returns:

- churn probability (calibrated),
- risk band — Low (< 0.30), Medium (0.30–0.70), High (≥ 0.70),
- the main contributing factors for that customer,
- a suggested retention action matched to the risk band.

Verified examples: a 2-month, month-to-month, fibre, electronic-check
customer at $95/month scores **75.3% (High)**; a 60-month, two-year-contract,
autopay customer scores **11.7% (Low)**.

## 9. Business intelligence dashboard & SQL

- `dashboard/dashboard.html` — self-contained Plotly dashboard (regenerated
  by the pipeline) with total customers, churn rate, retained customers,
  high-risk customers, churn by contract / payment method / tenure, monthly
  revenue at risk, and risk × value customer segmentation.
- `sql/queries.sql` — churn by contract, revenue at risk by risk band, and
  the top-50 high-risk customers, executed against the SQLite database
  `data/churn.db`; results are written to `outputs/sql_*.csv`.

## 10. Recommendations

1. **Move month-to-month customers to term contracts** — offer a 12-month
   price-lock to high-risk month-to-month customers; contract type shows the
   largest churn gap. Validate with a randomised holdout before scaling.
2. **Fix the first-12-months experience** — onboarding check-ins at months
   1, 3 and 6, since churn concentrates in year one.
3. **Bundle security + tech support for high-charge fibre customers** —
   target perceived value, not just price; test against a discount-only arm.
4. **Migrate electronic-check payers to automatic payment** — highest-churn
   payment method; a small autopay incentive also reduces payment friction.
5. **Run a scored retention queue, not blanket discounts** — prioritise by
   probability × monthly charges, cap discount spend, track save rate and
   margin.
6. **Instrument causes before claiming them** — log save-offer exposure,
   support contacts and outages so the next iteration can estimate causal
   uplift rather than associations.

## 11. How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/churn_project.py     # full pipeline: data → EDA → models → dashboard → PDF report
python src/predict.py           # CLI prediction demo
streamlit run app.py            # web prediction interface
```

Running the pipeline regenerates every output: processed/scored data, charts,
confusion matrices, SHAP plots, the trained model
(`models/best_churn_model.joblib`), the dashboard, and
`reports/final_business_report.pdf`. Binary artefacts are therefore not
required in version control.

## 12. Repository structure

```
app.py                  Streamlit prediction interface
requirements.txt        Python dependencies
data/                   raw, processed and scored datasets; SQLite database
src/churn_project.py    end-to-end pipeline (data, EDA, modelling, dashboard, report)
src/predict.py          prediction function + CLI
notebooks/              Jupyter analysis notebook
models/                 saved calibrated model + metadata
outputs/                charts, tables, model comparison, run summary
dashboard/              Plotly dashboard (generated)
reports/                EDA report (Markdown) and final business report (PDF, generated)
sql/queries.sql         SQL analysis queries
docs/                   this documentation
```

## 13. Limitations & production readiness

- Trained on a **static snapshot** — no temporal (train-on-past,
  test-on-future) validation, so performance on future customers is unproven.
- No drift monitoring, retraining schedule, or CRM integration.
- Retention actions are rule-based suggestions, not measured causal uplift.
- A Power BI file was not produced; the brief allowed "Power BI or Plotly",
  so an interactive Plotly dashboard is provided instead.

**Verdict: prototype.** Before production use: validate on a later time
period, re-check calibration on newer data, add monitoring and retraining,
and A/B test retention offers.
