# Power BI Dashboard — Customer Churn Analytics

An import-ready Power BI dashboard pack built on the scored IBM Telco
customer churn dataset (7,043 customers). Everything needed to build the
dashboard in Power BI Desktop is in this folder: the prepared dataset, DAX
measures, a Power Query script, a report theme, and a page-by-page layout
guide with the exact visuals to add.

> **Honest note:** a `.pbix` file cannot be generated outside Power BI
> Desktop (it is a proprietary binary format), so this pack contains every
> ingredient instead. Following the steps below takes about 15 minutes and
> produces the finished dashboard, which you can then save as `.pbix` and
> publish to the Power BI Service.

**Live portfolio:** https://muse.ai/s/portfolio-website-xif6xy3xcxhmtxce/qFpAlzienZbPn99yhB5IMnpPrR8bv2w8owqfw8RfVuk
**Author:** Muhammad Muneeb ul Hassan — https://github.com/sardarmuneeb275 ·
https://www.linkedin.com/in/muneeb-ul-hassan-22845027b/

## What's inside

```
powerbi/
  data/customer_churn_powerbi.csv   prepared dataset (7,043 rows, friendly column names)
  measures.dax                      all DAX measures (copy-paste ready)
  power_query.pq                    Power Query (M) script for data types & cleaning
  theme.json                        report theme (import via View > Themes > Browse)
  dashboard_layout.md               page-by-page visual layout guide
```

## Build it in Power BI Desktop (15 minutes)

1. **Get data:** Home → Get data → Text/CSV → select
   `data/customer_churn_powerbi.csv` → Transform Data.
2. **Power Query:** Home → Advanced Editor → replace the script with the
   contents of `power_query.pq` (update the file path on the first line) →
   Done → Close & Apply.
3. **Theme:** View → Themes → Browse for themes → select `theme.json`.
4. **Measures:** Modeling → New measure, paste each measure from
   `measures.dax` one at a time.
5. **Visuals:** build the three pages exactly as described in
   `dashboard_layout.md`.
6. **Save & publish:** File → Save as `Customer_Churn_Dashboard.pbix`, then
   Home → Publish to share it from the Power BI Service.

## Headline numbers the dashboard will show

| KPI | Value |
|---|---|
| Total customers | 7,043 |
| Churn rate | 26.54% |
| Retained customers | 5,174 |
| High-risk customers (model) | 528 |
| Monthly revenue at risk (high-risk) | $44,266 |
| Month-to-month churn | 42.71% |
| Two-year contract churn | 2.83% |

These match the machine-learning project in the parent repository
(ROC-AUC 0.8416; see `../docs/PROJECT_DOCUMENTATION.md`).
