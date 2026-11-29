"""Customer churn risk predictor. Run from the project root with:
    python -m streamlit run app/app.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.predict import load_artifacts, score_customer

st.set_page_config(page_title="Churn Risk Predictor", layout="wide")


@st.cache_resource
def get_artifacts():
    return load_artifacts()


artifacts = get_artifacts()

st.title("Customer Churn Risk Predictor")
st.caption("Demo built on the public IBM Telco sample data. The campaign costs below are assumptions, "
           "so do not use this for real decisions.")

left, mid, right = st.columns(3)
with left:
    st.subheader("Account")
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    monthly = st.number_input("Monthly charge ($)", 18.0, 120.0, 70.0, step=1.0)
    total = st.number_input("Total charges so far ($), 0 = estimate from tenure", 0.0, 9000.0, 0.0, step=10.0)
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
with mid:
    st.subheader("Services")
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    phone = st.selectbox("Phone service", ["Yes", "No"])
    lines = st.selectbox("Multiple lines", ["No", "Yes"])
    has_net = internet != "No"
    sec = st.selectbox("Online security", ["No", "Yes"], disabled=not has_net)
    backup = st.selectbox("Online backup", ["No", "Yes"], disabled=not has_net)
    protect = st.selectbox("Device protection", ["No", "Yes"], disabled=not has_net)
    tech = st.selectbox("Tech support", ["No", "Yes"], disabled=not has_net)
    tv = st.selectbox("Streaming TV", ["No", "Yes"], disabled=not has_net)
    movies = st.selectbox("Streaming movies", ["No", "Yes"], disabled=not has_net)
with right:
    st.subheader("Customer")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])

raw = dict(gender=gender, SeniorCitizen=senior, Partner=partner, Dependents=dependents, tenure=tenure,
           PhoneService=phone, MultipleLines=lines, InternetService=internet, OnlineSecurity=sec,
           OnlineBackup=backup, DeviceProtection=protect, TechSupport=tech, StreamingTV=tv,
           StreamingMovies=movies, Contract=contract, PaperlessBilling=paperless,
           PaymentMethod=payment, MonthlyCharges=monthly, TotalCharges=total)

if st.button("Predict churn risk", type="primary"):
    out = score_customer(raw, artifacts)
    p, be, gain = out["probability"], out["break_even"], out["expected_gain"]
    level = "High" if p >= be else ("Medium" if p >= 0.5 * be else "Low")

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Churn probability", f"{p:.0%}")
    c2.metric("Risk level", level)
    c3.metric("Expected profit of contacting", f"${gain:,.0f}")

    if gain > 0:
        st.success(f"Recommendation: contact this customer. Their churn probability ({p:.0%}) is above the "
                   f"break-even point of {be:.0%} for a ${monthly:,.0f} monthly bill.")
    else:
        st.info(f"Recommendation: do not contact. Their churn probability ({p:.0%}) is below the "
                f"break-even point of {be:.0%} for a ${monthly:,.0f} monthly bill.")

    a, b = st.columns(2)
    with a:
        st.markdown("**Pushing the risk up**")
        for k in out["reasons_up"]:
            st.write(f"- {k}")
        if not out["reasons_up"]:
            st.write("- nothing notable")
    with b:
        st.markdown("**Pushing the risk down**")
        for k in out["reasons_down"]:
            st.write(f"- {k}")
        if not out["reasons_down"]:
            st.write("- nothing notable")

    chart = pd.Series({**out["reasons_up"], **out["reasons_down"]}).sort_values()
    if len(chart):
        st.bar_chart(chart, horizontal=True)
        st.caption("Bars show each factor's push on the log-odds of churn, compared with an average customer.")

    with st.expander("Campaign assumptions used"):
        st.json(out["assumptions"])