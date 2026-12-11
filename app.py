"""Streamlit prediction interface. Run:  streamlit run app.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
import streamlit as st
from predict import predict

st.title("Customer Churn Prediction")
st.caption("Prototype decision support. Factors shown are model associations, not causes.")
with st.form("customer"):
    tenure = st.slider("Tenure (months)", 0, 72, 2)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    monthly = st.number_input("Monthly charges ($)", 0.0, 200.0, 95.0)
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                            "Bank transfer (automatic)", "Credit card (automatic)"])
    support = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
    security = st.selectbox("Online security", ["Yes", "No", "No internet service"])
    submitted = st.form_submit_button("Predict churn risk")

if submitted:
    result = predict({"tenure": tenure, "Contract": contract, "InternetService": internet,
                      "MonthlyCharges": monthly, "TotalCharges": monthly * max(tenure, 1),
                      "PaymentMethod": payment, "TechSupport": support,
                      "OnlineSecurity": security})
    st.metric("Churn probability", f"{result['churn_probability']:.1%}",
              delta=f"{result['risk_band']} risk")
    st.subheader("Main contributing factors")
    for factor in result["main_factors"]:
        st.write(f"- {factor}")
    st.subheader("Suggested retention action")
    st.success(result["suggested_retention_action"])
    st.caption(result["note"])
