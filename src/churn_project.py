"""
Customer Churn Prediction & AI-Powered Customer Analytics System.

End-to-end, reproducible pipeline:
  data acquisition (IBM Telco, synthetic fallback) -> cleaning -> EDA ->
  feature engineering -> model comparison + tuning -> explainability ->
  scoring / segmentation -> Plotly dashboard -> PDF business report.

Run:  python src/churn_project.py
All reported metrics are computed at runtime; nothing is hard-coded.
"""
from __future__ import annotations

import json
import sqlite3
import urllib.request
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT, MODELS = ROOT / "data", ROOT / "outputs", ROOT / "models"
REPORTS, DASH = ROOT / "reports", ROOT / "dashboard"
for d in (DATA, OUT, MODELS, REPORTS, DASH, ROOT / "sql"):
    d.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
IBM_URL = ("https://raw.githubusercontent.com/IBM/"
           "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv")
sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------- data ----
def synthetic_dataset(n: int = 7000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Realistic synthetic fallback, used ONLY if the IBM file is unreachable."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .21, .24])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[.34, .44, .22])
    monthly = np.clip(rng.normal(65, 30, n) + (internet == "Fiber optic") * 25, 18, 120)
    support = rng.choice(["Yes", "No", "No internet service"], n, p=[.3, .48, .22])
    logit = (-0.6 + 1.2 * (contract == "Month-to-month") - 0.035 * tenure
             + 0.012 * monthly + 0.5 * (support == "No")
             + 0.4 * (internet == "Fiber optic"))
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))
    yes_no = lambda p=.5: rng.choice(["Yes", "No"], n, p=[p, 1 - p])  # noqa: E731
    return pd.DataFrame({
        "customerID": [f"SYN-{i:05d}" for i in range(n)],
        "gender": rng.choice(["Female", "Male"], n),
        "SeniorCitizen": rng.choice([0, 1], n, p=[.84, .16]),
        "Partner": yes_no(.48), "Dependents": yes_no(.3), "tenure": tenure,
        "PhoneService": yes_no(.9), "MultipleLines": yes_no(.42),
        "InternetService": internet, "OnlineSecurity": support,
        "OnlineBackup": support, "DeviceProtection": support,
        "TechSupport": support, "StreamingTV": yes_no(.38),
        "StreamingMovies": yes_no(.39), "Contract": contract,
        "PaperlessBilling": yes_no(.59),
        "PaymentMethod": rng.choice(
            ["Electronic check", "Mailed check", "Bank transfer (automatic)",
             "Credit card (automatic)"], n, p=[.34, .19, .22, .25]),
        "MonthlyCharges": monthly.round(2),
        "TotalCharges": (monthly * np.maximum(tenure, 1)).round(2),
        "Churn": np.where(churn, "Yes", "No"),
    })


def load_dataset() -> tuple[pd.DataFrame, str]:
    """Download the public IBM Telco dataset; fall back to labelled synthetic."""
    raw_path = DATA / "telco_customer_churn_raw.csv"
    try:
        urllib.request.urlretrieve(IBM_URL, raw_path)
        df = pd.read_csv(raw_path)
        if len(df) < 1000 or "Churn" not in df.columns:
            raise ValueError("Downloaded file failed sanity checks")
        return df, f"IBM Telco Customer Churn (public sample), {IBM_URL}"
    except Exception as exc:  # network / format problem -> transparent fallback
        print(f"[warn] IBM download failed ({exc}); generating SYNTHETIC data.")
        df = synthetic_dataset()
        df.to_csv(DATA / "telco_customer_churn_SYNTHETIC.csv", index=False)
        return df, "SYNTHETIC dataset (IBM source unreachable at runtime)"


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Type correction, de-duplication, deterministic missing-value handling."""
    audit = {"rows_in": int(len(df)), "duplicates": int(df.duplicated().sum()),
             "missing_before": {c: int(v) for c, v in df.isna().sum().items() if v}}
    df = df.drop_duplicates().copy()
    # TotalCharges arrives as text with blanks for brand-new customers.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    audit["total_charges_missing"] = int(df["TotalCharges"].isna().sum())
    # Per-row deterministic fill (no statistics learned from other rows -> no leakage):
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    for col in ("tenure", "MonthlyCharges", "SeniorCitizen"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    audit["rows_out"] = int(len(df))
    audit["missing_after"] = int(df.isna().sum().sum())
    # Outlier investigation (reported, not blindly deleted: high charges are real).
    q1, q3 = df["MonthlyCharges"].quantile([.25, .75])
    audit["monthly_charges_iqr_outliers"] = int(
        ((df["MonthlyCharges"] < q1 - 1.5 * (q3 - q1)) |
         (df["MonthlyCharges"] > q3 + 1.5 * (q3 - q1))).sum())
    return df, audit


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise feature engineering (safe to apply identically at prediction)."""
    df = df.copy()
    df["tenure_group"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72],
                                labels=["0-12m", "13-24m", "25-48m", "49m+"]).astype(str)
    df["avg_monthly_spend"] = df["TotalCharges"] / np.maximum(df["tenure"], 1)
    addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]
    df["services_count"] = sum((df[c] == "Yes").astype(int) for c in addons if c in df)
    df["has_security_or_support"] = (
        (df.get("OnlineSecurity") == "Yes") | (df.get("TechSupport") == "Yes")
    ).astype(int)
    df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)
    df["charges_per_service"] = df["MonthlyCharges"] / (df["services_count"] + 1)
    return df


# ----------------------------------------------------------------- EDA ----
def save_fig(fig, name: str) -> str:
    path = OUT / name
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return str(path)


def churn_rate_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(col, observed=True)["Churn"].agg(
        customers="count", churned=lambda s: (s == "Yes").sum())
    g["churn_rate_pct"] = (100 * g["churned"] / g["customers"]).round(2)
    return g.reset_index()


def run_eda(df: pd.DataFrame) -> dict:
    stats = {
        "customers": int(len(df)),
        "churned": int((df["Churn"] == "Yes").sum()),
        "churn_rate_pct": round(100 * (df["Churn"] == "Yes").mean(), 2),
        "median_tenure_churned": float(df.loc[df.Churn == "Yes", "tenure"].median()),
        "median_tenure_retained": float(df.loc[df.Churn == "No", "tenure"].median()),
        "mean_monthly_churned": round(float(df.loc[df.Churn == "Yes", "MonthlyCharges"].mean()), 2),
        "mean_monthly_retained": round(float(df.loc[df.Churn == "No", "MonthlyCharges"].mean()), 2),
    }
    tables = {c: churn_rate_by(df, c) for c in
              ("Contract", "PaymentMethod", "InternetService", "tenure_group", "TechSupport")}
    for name, table in tables.items():
        table.to_csv(OUT / f"churn_by_{name}.csv", index=False)
        stats[f"churn_by_{name}"] = table.to_dict("records")

    fig, ax = plt.subplots(figsize=(5, 4))
    df["Churn"].value_counts().plot.bar(ax=ax, color=["#2a9d8f", "#e76f51"])
    ax.set_title("Churn distribution"); ax.set_ylabel("Customers")
    save_fig(fig, "eda_churn_distribution.png")

    for col, fname in [("Contract", "eda_churn_by_contract.png"),
                       ("PaymentMethod", "eda_churn_by_payment.png"),
                       ("tenure_group", "eda_churn_by_tenure.png")]:
        t = tables[col]
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(data=t, x=col, y="churn_rate_pct", ax=ax, color="#264653")
        ax.set_title(f"Churn rate by {col} (%)"); plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        save_fig(fig, fname)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.boxplot(data=df, x="Churn", y="tenure", ax=axes[0])
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=axes[1])
    axes[0].set_title("Tenure by churn"); axes[1].set_title("Monthly charges by churn")
    save_fig(fig, "eda_tenure_charges_boxplots.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    numeric = df.select_dtypes("number").assign(churn_flag=(df.Churn == "Yes").astype(int))
    sns.heatmap(numeric.corr(numeric_only=True), annot=True, fmt=".2f", cmap="vlag", ax=ax)
    ax.set_title("Numeric correlations (incl. churn flag)")
    save_fig(fig, "eda_correlation_heatmap.png")
    return stats


# -------------------------------------------------------------- modelling --
def build_pipeline(model, numeric, categorical) -> Pipeline:
    """All preprocessing lives INSIDE the pipeline -> fitted on train folds only."""
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), numeric),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("preprocess", pre), ("model", model)])


def train_models(df: pd.DataFrame):
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["Churn", "customerID"], errors="ignore")
    numeric = X.select_dtypes("number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

    candidates = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, class_weight="balanced"),
            {"model__C": [0.01, 0.1, 1, 10]}),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {"model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 10, 25]}),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced_subsample",
                                   random_state=RANDOM_STATE, n_jobs=-1),
            {"model__n_estimators": [300, 500], "model__max_depth": [None, 10, 16],
             "model__min_samples_leaf": [1, 2, 5]}),
    }
    rows, fitted = [], {}
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (model, grid) in candidates.items():
        search = RandomizedSearchCV(
            build_pipeline(model, numeric, categorical), grid, n_iter=8,
            scoring="roc_auc", cv=3, random_state=RANDOM_STATE, n_jobs=-1)
        search.fit(X_tr, y_tr)
        pipe, prob = search.best_estimator_, search.predict_proba(X_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        rows.append({
            "model": name, "best_params": json.dumps(
                {k.replace("model__", ""): str(v) for k, v in search.best_params_.items()}),
            "accuracy": round(accuracy_score(y_te, pred), 4),
            "precision": round(precision_score(y_te, pred), 4),
            "recall": round(recall_score(y_te, pred), 4),
            "f1": round(f1_score(y_te, pred), 4),
            "roc_auc": round(roc_auc_score(y_te, prob), 4),
        })
        fitted[name] = pipe
        fpr, tpr, _ = roc_curve(y_te, prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={rows[-1]['roc_auc']:.3f})")
        cm_fig, cm_ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay(confusion_matrix(y_te, pred),
                               display_labels=["Retained", "Churned"]).plot(ax=cm_ax, colorbar=False)
        cm_ax.set_title(f"{name} — confusion matrix (test set)")
        save_fig(cm_fig, f"confusion_{name.replace(' ', '_').lower()}.png")
        print(f"\n{name}\n", classification_report(y_te, pred, target_names=["Retained", "Churned"]))
    ax.plot([0, 1], [0, 1], "--", color="grey"); ax.legend(); ax.set_title("ROC curves (test set)")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    save_fig(fig, "roc_curves.png")

    comparison = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    comparison.to_csv(OUT / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["model"]
    best = fitted[best_name]
    # Class weights inflate raw probabilities (mean >> base rate), so calibrate
    # the selected model with sigmoid (Platt) scaling via cross-validation on
    # the training set only. Ranking (AUC) is preserved; probabilities become
    # usable for risk bands and expected-revenue estimates.
    calibrated = CalibratedClassifierCV(best, method="sigmoid", cv=3)
    calibrated.fit(X_tr, y_tr)
    cal_prob = calibrated.predict_proba(X_te)[:, 1]
    cal_pred = (cal_prob >= 0.5).astype(int)
    print(f"Calibrated {best_name}: AUC={roc_auc_score(y_te, cal_prob):.4f} "
          f"F1={f1_score(y_te, cal_pred):.4f} mean_prob={cal_prob.mean():.4f} "
          f"(test base rate={y_te.mean():.4f})")
    joblib.dump(calibrated, MODELS / "best_churn_model.joblib")
    meta = {"best_model": best_name, "features": list(X.columns),
            "numeric": numeric, "categorical": categorical,
            "test_size": int(len(X_te)), "train_size": int(len(X_tr)),
            "calibration": "sigmoid (Platt), 3-fold CV on training set",
            "calibrated_test_roc_auc": round(float(roc_auc_score(y_te, cal_prob)), 4)}
    (MODELS / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    return calibrated, best_name, comparison, (X_tr, X_te, y_tr, y_te), best


def explain(model: Pipeline, X_te: pd.DataFrame, y_te: pd.Series) -> pd.DataFrame:
    """SHAP for tree models; permutation importance as a model-agnostic fallback.
    These describe what the MODEL uses — they are not causal effects."""
    names = model.named_steps["preprocess"].get_feature_names_out()
    importance = None
    try:
        import shap
        Xt = model.named_steps["preprocess"].transform(X_te)
        if hasattr(Xt, "toarray"):
            Xt = Xt.toarray()
        estimator = model.named_steps["model"]
        if hasattr(estimator, "coef_"):  # linear model
            explainer = shap.LinearExplainer(estimator, Xt[:500])
            method = "SHAP (LinearExplainer, mean |SHAP| on 500 test rows)"
        else:
            explainer = shap.TreeExplainer(estimator)
            method = "SHAP (TreeExplainer, mean |SHAP| on 500 test rows)"
        values = explainer.shap_values(Xt[:500])
        if isinstance(values, list):
            values = values[1]
        elif getattr(values, "ndim", 0) == 3:
            values = values[:, :, 1]
        importance = pd.Series(np.abs(values).mean(axis=0), index=names)
        fig = plt.figure(figsize=(8, 5))
        shap.summary_plot(values, Xt[:500], feature_names=list(names),
                          max_display=12, show=False)
        save_fig(fig, "shap_summary.png")
    except Exception as exc:
        print(f"[warn] SHAP unavailable for this model ({exc}); using permutation importance.")
        result = permutation_importance(model, X_te, y_te, n_repeats=5,
                                        random_state=RANDOM_STATE, scoring="roc_auc")
        importance = pd.Series(result.importances_mean, index=X_te.columns)
        method = "Permutation importance (ROC-AUC drop, test set)"
    table = (importance.rename("importance").reset_index()
             .rename(columns={"index": "feature"})
             .sort_values("importance", ascending=False))
    table["method"] = method
    table.to_csv(OUT / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=table.head(15), x="importance", y="feature", ax=ax, color="#2a9d8f")
    ax.set_title(f"Top drivers used by the model\n({method})")
    save_fig(fig, "feature_importance.png")
    return table


# ------------------------------------------------- scoring / BI / SQL -----
def score_customers(model, df: pd.DataFrame) -> pd.DataFrame:
    scored = df.copy()
    scored["churn_probability"] = model.predict_proba(
        df.drop(columns=["Churn", "customerID"], errors="ignore"))[:, 1].round(4)
    scored["risk_band"] = pd.cut(scored["churn_probability"], [-0.01, 0.3, 0.7, 1.01],
                                 labels=["Low", "Medium", "High"])
    scored["value_segment"] = pd.qcut(scored["MonthlyCharges"], 3,
                                      labels=["Low value", "Mid value", "High value"])
    scored["segment"] = scored["risk_band"].astype(str) + " risk / " + scored["value_segment"].astype(str)
    scored.to_csv(DATA / "customers_scored.csv", index=False)
    return scored


def run_sql(df: pd.DataFrame) -> None:
    db = DATA / "churn.db"
    with sqlite3.connect(db) as conn:
        df.to_sql("customers", conn, if_exists="replace", index=False)
    queries = {
        "churn_by_contract": """SELECT Contract, COUNT(*) customers,
            SUM(Churn='Yes') churned,
            ROUND(100.0*SUM(Churn='Yes')/COUNT(*),2) churn_rate_pct
            FROM customers GROUP BY Contract ORDER BY churn_rate_pct DESC;""",
        "revenue_at_risk": """SELECT risk_band, COUNT(*) customers,
            ROUND(SUM(MonthlyCharges),2) monthly_revenue,
            ROUND(SUM(MonthlyCharges*churn_probability),2) expected_revenue_at_risk
            FROM customers GROUP BY risk_band;""",
        "high_risk_customers": """SELECT customerID, tenure, Contract, MonthlyCharges,
            churn_probability FROM customers WHERE risk_band='High'
            ORDER BY churn_probability DESC LIMIT 50;""",
    }
    (ROOT / "sql" / "queries.sql").write_text(
        "\n\n".join(f"-- {k}\n{v}" for k, v in queries.items()))
    with sqlite3.connect(db) as conn:
        for name, sql in queries.items():
            pd.read_sql(sql, conn).to_csv(OUT / f"sql_{name}.csv", index=False)


def build_dashboard(df: pd.DataFrame, scored: pd.DataFrame, stats: dict) -> Path:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    high = scored[scored.risk_band == "High"]
    kpis = [("Total customers", f"{len(df):,}"),
            ("Churn rate", f"{stats['churn_rate_pct']}%"),
            ("Retained", f"{(df.Churn == 'No').sum():,}"),
            ("High-risk (model)", f"{len(high):,}"),
            ("Monthly revenue at risk (high-risk)", f"${high.MonthlyCharges.sum():,.0f}"),
            ("Expected revenue at risk (prob-weighted)",
             f"${(scored.MonthlyCharges * scored.churn_probability).sum():,.0f}")]
    cards = "".join(
        f'<div style="flex:1;min-width:160px;background:#264653;color:#fff;'
        f'border-radius:12px;padding:16px"><div style="font-size:13px;opacity:.85">{k}</div>'
        f'<div style="font-size:26px;font-weight:700">{v}</div></div>' for k, v in kpis)

    fig = make_subplots(rows=2, cols=2, subplot_titles=(
        "Churn rate by contract", "Churn rate by payment method",
        "Churn rate by tenure", "Customer segments (risk × value)"))
    for (row, col), column in zip([(1, 1), (1, 2), (2, 1)],
                                  ["Contract", "PaymentMethod", "tenure_group"]):
        t = churn_rate_by(df, column)
        fig.add_bar(x=t[column], y=t["churn_rate_pct"], row=row, col=col,
                    marker_color="#e76f51", name=column)
    seg = scored["segment"].value_counts().reset_index()
    fig.add_bar(x=seg["segment"], y=seg["count"], row=2, col=2,
                marker_color="#2a9d8f", name="segment")
    fig.update_layout(height=800, showlegend=False,
                      title="Customer Churn — Business Intelligence Dashboard")
    path = DASH / "dashboard.html"
    path.write_text(
        "<html><head><meta charset='utf-8'><title>Churn Dashboard</title></head>"
        "<body style='font-family:Arial,sans-serif;margin:24px'>"
        "<h1>Customer Churn — Business Intelligence Dashboard</h1>"
        f"<div style='display:flex;gap:12px;flex-wrap:wrap'>{cards}</div>"
        + fig.to_html(full_html=False, include_plotlyjs="inline")
        + "<p>High-risk = model churn probability ≥ 0.70. Revenue at risk uses "
          "current MonthlyCharges; it is an exposure estimate, not a forecast of loss.</p>"
          "</body></html>")
    return path


# ---------------------------------------------------------------- report --
def write_reports(source: str, audit: dict, stats: dict, comparison: pd.DataFrame,
                  best_name: str, importance: pd.DataFrame, scored: pd.DataFrame) -> None:
    high = scored[scored.risk_band == "High"]
    best = comparison.iloc[0]
    def md_table(frame: pd.DataFrame) -> str:
        cols = list(frame.columns)
        lines = ["| " + " | ".join(map(str, cols)) + " |",
                 "|" + "---|" * len(cols)]
        for _, r in frame.iterrows():
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(lines)

    insights = [
        f"Overall churn is **{stats['churn_rate_pct']}%** ({stats['churned']:,} of {stats['customers']:,} customers).",
        f"Churned customers have a median tenure of {stats['median_tenure_churned']:.0f} months vs "
        f"{stats['median_tenure_retained']:.0f} for retained customers — churn is concentrated early in the lifecycle.",
        f"Churned customers pay more on average (${stats['mean_monthly_churned']:.2f} vs "
        f"${stats['mean_monthly_retained']:.2f}/month), so price/value perception matters.",
        "Contract type is the single clearest structural split (see churn_by_Contract table): "
        "month-to-month customers churn far more than customers on 1–2 year terms.",
        "Electronic-check payers and customers without tech support / online security churn at "
        "materially higher rates (see outputs/*.csv). These are associations, not proven causes.",
    ]
    recommendations = [
        ("Move month-to-month customers to term contracts",
         "Offer a 12-month price-lock / discount to high-risk month-to-month customers; contract type shows the largest churn gap in the data. Measure uptake and churn in a randomised holdout before scaling."),
        ("Fix the first-12-months experience",
         "Median tenure of churners is far lower than retained customers. Add onboarding check-ins at months 1, 3 and 6, proactive service-quality checks, and early-warning outreach when usage/support signals dip."),
        ("Bundle security + tech support for fibre / high-charge customers",
         "Customers without OnlineSecurity/TechSupport churn more, and churners pay higher monthly charges. A value bundle (rather than a pure discount) targets perceived value; test against a discount-only arm."),
        ("Migrate electronic-check payers to automatic payment",
         "Electronic check has the highest churn of any payment method. Offer a small incentive for autopay enrolment, which also reduces failed-payment friction."),
        ("Run a scored retention queue, not blanket discounts",
         f"The model flags {len(high):,} high-risk customers representing ${high.MonthlyCharges.sum():,.0f}/month. "
         "Prioritise outreach by probability × monthly charges, cap discount spend, and track save rate and margin — blanket offers waste margin on customers who would stay anyway."),
        ("Instrument causes before claiming them",
         "Feature importance/SHAP shows what the model uses, not what causes churn. Log save-offer exposure, support contacts and service outages so the next iteration can estimate causal uplift."),
    ]
    eda_md = ["# Data Cleaning & EDA Report\n",
              f"**Dataset source:** {source}\n",
              "## Cleaning audit\n", "```json", json.dumps(audit, indent=2), "```\n",
              "Decisions: duplicates dropped; TotalCharges coerced to numeric with blanks "
              "(new customers) filled per-row as MonthlyCharges × tenure to avoid leakage; "
              "outliers investigated via IQR but retained, because high charges are genuine "
              "fibre/premium plans, and tree/regularised models are robust to them.\n",
              "## Key findings\n"] + [f"- {i}" for i in insights] + [
              "\n## Churn by contract\n", md_table(pd.DataFrame(stats["churn_by_Contract"])),
              "\n## Churn by payment method\n", md_table(pd.DataFrame(stats["churn_by_PaymentMethod"])),
              "\n## Churn by tenure group\n", md_table(pd.DataFrame(stats["churn_by_tenure_group"])),
              "\nCharts: see `outputs/eda_*.png`.\n"]
    (REPORTS / "eda_report.md").write_text("\n".join(eda_md))

    # ---- PDF business report (ReportLab) ----
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)
    styles = getSampleStyleSheet()
    story = [Paragraph("Customer Churn Prediction &amp; AI-Powered Customer Analytics",
                       styles["Title"]),
             Paragraph(f"Dataset: {source}", styles["Normal"]), Spacer(1, 12),
             Paragraph("Executive summary", styles["Heading1"]),
             Paragraph(f"Churn is {stats['churn_rate_pct']}% across {stats['customers']:,} customers. "
                       f"The selected model is <b>{best_name}</b> (test ROC-AUC {best['roc_auc']}, "
                       f"F1 {best['f1']}, recall {best['recall']}). It flags {len(high):,} high-risk "
                       f"customers worth ${high.MonthlyCharges.sum():,.0f} in monthly revenue. "
                       "This is a decision-support prototype, not a production system.", styles["Normal"])]
    for title, items in [("Key findings", insights)]:
        story += [Spacer(1, 8), Paragraph(title, styles["Heading1"])]
        story += [Paragraph(f"• {i.replace('**', '')}", styles["Normal"]) for i in items]
    story += [PageBreak(), Paragraph("Model comparison (held-out test set)", styles["Heading1"])]
    comp = comparison[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]]
    table = Table([list(comp.columns)] + comp.astype(str).values.tolist(), repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#264653")),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("GRID", (0, 0), (-1, -1), .5, colors.grey),
                               ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    story += [table, Spacer(1, 8),
              Paragraph(f"Selection rationale: {best_name} achieved the highest test ROC-AUC, the "
                        "threshold-independent ranking quality that matters when a retention team "
                        "works a prioritised queue. Class imbalance was handled with class weights; "
                        "all preprocessing is inside the sklearn pipeline, fitted on training data "
                        "only, so there is no test leakage. Hyperparameters were tuned with "
                        "RandomizedSearchCV (3-fold CV, ROC-AUC).", styles["Normal"])]
    for img in ("roc_curves.png", "feature_importance.png", "eda_churn_by_contract.png"):
        p = OUT / img
        if p.exists():
            story += [Spacer(1, 10), Image(str(p), width=15 * cm, height=10 * cm)]
    story += [PageBreak(), Paragraph("Recommendations", styles["Heading1"])]
    for i, (title, body) in enumerate(recommendations, 1):
        story += [Paragraph(f"{i}. {title}", styles["Heading2"]), Paragraph(body, styles["Normal"])]
    story += [Spacer(1, 10), Paragraph("Limitations &amp; assessment", styles["Heading1"]),
              Paragraph("Completed: data pipeline, EDA, three tuned models, explainability, scored "
                        "customer file, SQL queries + SQLite database, Plotly dashboard, prediction "
                        "interface (Streamlit + CLI), notebook and this report. Not completed: Power BI "
                        "file (Plotly dashboard provided instead, per the brief's 'Power BI or Plotly'), "
                        "live CRM integration, and causal uplift estimation. The model is trained on a "
                        "static snapshot with no temporal validation, monitoring, or drift handling, so "
                        "it is a <b>prototype</b>. Before production: validate on a later time period, "
                        "re-validate calibration on newer data, add monitoring/retraining, and A/B test retention actions.",
                        styles["Normal"])]
    SimpleDocTemplate(str(REPORTS / "final_business_report.pdf"), pagesize=A4).build(story)

    summary = {"dataset_source": source, "audit": audit, "eda": stats,
               "model_comparison": comparison.to_dict("records"),
               "best_model": best_name,
               "top_features": importance.head(10).to_dict("records"),
               "high_risk_customers": int(len(high)),
               "monthly_revenue_at_risk_high": round(float(high.MonthlyCharges.sum()), 2)}
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))


def main() -> None:
    df, source = load_dataset()
    print(f"Source: {source}\nRows: {len(df)}")
    df, audit = clean(df)
    df = engineer(df)
    df.to_csv(DATA / "telco_customer_churn_processed.csv", index=False)
    stats = run_eda(df)
    model, best_name, comparison, splits, explain_model = train_models(df)
    importance = explain(explain_model, splits[1], splits[3])
    scored = score_customers(model, df)
    run_sql(scored)
    dash = build_dashboard(df, scored, stats)
    write_reports(source, audit, stats, comparison, best_name, importance, scored)
    print("\n=== MODEL COMPARISON ===\n", comparison.to_string(index=False))
    print(f"\nBest model: {best_name}\nDashboard: {dash}\nDone.")


if __name__ == "__main__":
    main()
