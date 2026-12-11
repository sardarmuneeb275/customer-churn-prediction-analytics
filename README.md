# Customer Churn Prediction & AI-Powered Customer Analytics System

🌐 **Live portfolio:** https://muse.ai/s/portfolio-website-xif6xy3xcxhmtxce/qFpAlzienZbPn99yhB5IMnpPrR8bv2w8owqfw8RfVuk
👤 **Author:** Muhammad Muneeb ul Hassan · [GitHub](https://github.com/sardarmuneeb275) · [LinkedIn](https://www.linkedin.com/in/muneeb-ul-hassan-22845027b/)
📊 **Power BI dashboard pack:** see [`powerbi/`](powerbi/README.md) — prepared dataset, DAX measures, Power Query script, theme and layout guide.

End-to-end data science project on the **IBM Telco Customer Churn** public sample
dataset (7,043 customers, downloaded at runtime from IBM's GitHub; a clearly
labelled synthetic fallback is built in if the source is unreachable).

## Actual results (computed by running the pipeline — not illustrative)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression (selected)** | 0.7395 | 0.5060 | 0.7888 | 0.6165 | **0.8416** |
| Random Forest | 0.7743 | 0.5588 | 0.7112 | 0.6259 | 0.8394 |
| Decision Tree | 0.7573 | 0.5303 | 0.7487 | 0.6208 | 0.8331 |

Held-out stratified test set: 1,409 customers. The selected model is then
sigmoid-calibrated (3-fold CV on training data) so probabilities are usable:
calibrated test ROC-AUC 0.8417, mean predicted probability 0.268 vs a 0.265
base rate. It flags **528 high-risk customers** (probability ≥ 0.70)
representing **$44,266/month** in revenue at risk.

Full documentation: [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md)

Key findings: churn 26.54% overall; month-to-month 42.71% vs two-year 2.83%;
electronic check 45.29% vs automatic payment ~15–17%; tenure 0–12 months
47.44% vs 49+ months 9.51%; fibre optic 41.89%. See `reports/`.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/churn_project.py     # full pipeline: data -> EDA -> models -> dashboard -> PDF
python src/predict.py           # CLI prediction demo
streamlit run app.py            # web prediction interface
open dashboard/dashboard.html   # Plotly BI dashboard (self-contained)
```

## Project structure

```
data/        raw, processed and scored datasets (+ churn.db, generated — see note)
src/         churn_project.py (pipeline), predict.py (prediction interface)
notebooks/   customer_churn_analysis.ipynb
models/      model_metadata.json (+ best_churn_model.joblib, generated — see note)
outputs/     CSV tables, run_summary.json (+ PNG charts, generated — see note)
dashboard/   dashboard.html (Plotly)
reports/     eda_report.md (+ final_business_report.pdf, generated — see note)
sql/         queries.sql (executed against data/churn.db; results in outputs/sql_*.csv)
app.py       Streamlit prediction UI
docs/        PROJECT_DOCUMENTATION.md (full project documentation)
```

> **Note on generated files:** the SQLite database (`data/churn.db`), the
> trained model (`models/best_churn_model.joblib`), the PNG charts in
> `outputs/` and the PDF report (`reports/final_business_report.pdf`) are
> deliberately not committed to this repository. Running
> `python src/churn_project.py` regenerates all of them.

## Method notes

- **No leakage:** all imputation/scaling/one-hot encoding lives inside the
  sklearn Pipeline, fitted on training folds only. `TotalCharges` blanks
  (11 new customers) are filled per-row as MonthlyCharges × tenure.
- **Imbalance:** class weights during training, then probability calibration.
- **Tuning:** RandomizedSearchCV, 3-fold CV, ROC-AUC scoring.
- **Explainability:** SHAP (LinearExplainer). SHAP shows what the model uses,
  **not** what causes churn.
- **Selection rationale:** highest ROC-AUC and recall — best for a prioritised
  retention queue. Random Forest is preferable if outreach capacity is tight
  (higher precision/F1).

## Status

**Prototype, not production-ready.** Static snapshot with no temporal
validation, drift monitoring, retraining schedule or CRM integration.
Power BI was not produced; the brief allowed "Power BI or Plotly", so a
self-contained Plotly dashboard is provided.
