"""Prediction interface (CLI + importable function).

Usage:
  python src/predict.py            # demo customer
  python src/predict.py --json '{"tenure": 2, "Contract": "Month-to-month", ...}'

Returns churn probability, risk band, main contributing factors and a
suggested retention action. Factors describe associations the model uses;
they are NOT causal claims.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import joblib
import pandas as pd
from churn_project import engineer

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.0, "TotalCharges": 190.0,
}


def predict(customer: dict) -> dict:
    model = joblib.load(ROOT / "models" / "best_churn_model.joblib")
    meta = json.loads((ROOT / "models" / "model_metadata.json").read_text())
    row = {**DEFAULTS, **customer}
    frame = engineer(pd.DataFrame([row]))
    for col in meta["features"]:
        if col not in frame:
            frame[col] = DEFAULTS.get(col, 0)
    prob = float(model.predict_proba(frame[meta["features"]])[:, 1][0])
    band = "High" if prob >= 0.7 else "Medium" if prob >= 0.3 else "Low"

    factors = []
    if row["Contract"] == "Month-to-month":
        factors.append("Month-to-month contract (no term commitment)")
    if row["tenure"] <= 12:
        factors.append(f"Short tenure ({row['tenure']} months) — churn concentrates in year one")
    if row.get("TechSupport") == "No" or row.get("OnlineSecurity") == "No":
        factors.append("No tech support / online security add-on")
    if row["PaymentMethod"] == "Electronic check":
        factors.append("Electronic-check payment (highest-churn payment method)")
    if row["MonthlyCharges"] >= 80:
        factors.append(f"High monthly charges (${row['MonthlyCharges']:.2f})")
    if row["InternetService"] == "Fiber optic":
        factors.append("Fibre-optic service (higher price point in this dataset)")
    if not factors:
        factors.append("No major risk markers present; profile resembles retained customers")

    action = {
        "High": "Priority retention outreach within 7 days: offer a 12-month price-lock or "
                "security/support bundle; log the offer and outcome for uplift measurement.",
        "Medium": "Targeted value check-in: bundle review + autopay incentive; re-score next month.",
        "Low": "No discount. Standard engagement / loyalty communications only.",
    }[band]
    return {"churn_probability": round(prob, 4), "risk_band": band,
            "main_factors": factors, "suggested_retention_action": action,
            "note": "Factors are model associations, not proven causes of churn."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", help="Customer fields as a JSON object")
    args = parser.parse_args()
    result = predict(json.loads(args.json) if args.json else {})
    print(json.dumps(result, indent=2))
    (ROOT / "outputs" / "prediction_example.json").write_text(json.dumps(result, indent=2))
