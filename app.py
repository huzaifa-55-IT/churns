from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "churn_pipeline.pkl"


@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)


def predict_churn(customer_data, pipeline=None):
    """Predict churn for one or more customers."""
    if pipeline is None:
        pipeline = load_pipeline()

    if isinstance(customer_data, dict):
        customer_data = pd.DataFrame([customer_data])

    predictions = pipeline.predict(customer_data)
    probabilities = pipeline.predict_proba(customer_data)[:, 1]

    return pd.DataFrame({
        "prediction": predictions,
        "prediction_label": np.where(predictions == 1, "Churn", "No Churn"),
        "churn_probability": probabilities.round(4),
    })


st.set_page_config(page_title="Customer Churn Prediction", page_icon=":bar_chart:", layout="wide")
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f6f9ff 0%, #f8fbff 48%, #f2f7ff 100%);
    }
    .block-container {
        max-width: 1050px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .hero {
        padding: 1.8rem 2rem;
        margin-bottom: 1.5rem;
        border-radius: 20px;
        color: white;
        background: linear-gradient(115deg, #172554, #2563eb 72%, #38bdf8);
        box-shadow: 0 12px 30px rgba(37, 99, 235, .18);
    }
    .hero h1 {
        margin: 0 0 .45rem;
        font-size: 2.15rem;
        color: white;
    }
    .hero p {
        margin: 0;
        color: #dbeafe;
        font-size: 1rem;
    }
    div[data-testid="stForm"] {
        padding: 1.5rem;
        border: 1px solid #e2e8f0;
        border-radius: 18px;
        background: rgba(255, 255, 255, .9);
        box-shadow: 0 8px 24px rgba(15, 23, 42, .06);
    }
    div.stButton > button[kind="primaryFormSubmit"] {
        border: 0;
        border-radius: 10px;
        min-height: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #2563eb, #0ea5e9);
    }
    </style>
    <div class="hero">
        <h1>Customer Churn Predictor</h1>
        <p>Enter a few customer details to estimate their likelihood of leaving.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("customer_form"):
    st.subheader("Customer details")
    st.caption("Complete the six fields below. Other customer attributes use preset values.")
    col1, col2, col3 = st.columns(3)

    with col1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=3, step=1)
        monthlycharges = st.number_input("Monthly Charges", min_value=0.0, value=89.90, step=0.01)

    with col2:
        internetservice = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    with col3:
        paymentmethod = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        totalcharges = st.number_input("Total Charges", min_value=0.0, value=269.70, step=0.01)

    submitted = st.form_submit_button("✨  Predict churn", use_container_width=True, type="primary")


if submitted:
    customer_data = {
        "gender": "Female",
        "seniorcitizen": 0,
        "partner": "No",
        "dependents": "No",
        "tenure": int(tenure),
        "phoneservice": "Yes",
        "multiplelines": "No",
        "internetservice": internetservice,
        "onlinesecurity": "No",
        "onlinebackup": "No",
        "deviceprotection": "No",
        "techsupport": "No",
        "streamingtv": "Yes",
        "streamingmovies": "Yes",
        "contract": contract,
        "paperlessbilling": "Yes",
        "paymentmethod": paymentmethod,
        "monthlycharges": float(monthlycharges),
        "totalcharges": float(totalcharges),
    }

    result = predict_churn(customer_data)
    prediction = result.iloc[0]
    probability = float(prediction["churn_probability"])

    st.subheader("Your prediction")
    with st.container(border=True):
        result_col, probability_col = st.columns([1, 2])
        with result_col:
            if prediction["prediction_label"] == "Churn":
                st.error("⚠️ Likely to churn")
            else:
                st.success("✅ Likely to stay")
        with probability_col:
            st.metric("Churn probability", f"{probability:.1%}")
            st.progress(probability, text="Estimated chance of churn")

    with st.expander("View submitted customer details"):
        st.json(customer_data)
