import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and preprocessor
model = joblib.load("lr.joblib")
preprocessor = joblib.load("preprocessing.joblib")

# Streamlit setup
st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="centered")
st.title("📉 Customer Churn Prediction App")
st.write("Predict whether a customer is likely to churn based on their demographics and service details.")

# Sidebar Inputs
st.sidebar.header("🧾 Customer Information")

# Collect user input
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior = st.sidebar.selectbox("Senior Citizen", [0, 1])
partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])
tenure = st.sidebar.number_input("Tenure (in months)", min_value=0, max_value=100, value=12)
phoneservice = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
multiplelines = st.sidebar.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
internetservice = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
onlinesecurity = st.sidebar.selectbox("Online Security", ["Yes", "No", "No internet service"])
onlinebackup = st.sidebar.selectbox("Online Backup", ["Yes", "No", "No internet service"])
deviceprotection = st.sidebar.selectbox("Device Protection", ["Yes", "No", "No internet service"])
techsupport = st.sidebar.selectbox("Tech Support", ["Yes", "No", "No internet service"])
streamingtv = st.sidebar.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
streamingmovies = st.sidebar.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperlessbilling = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
paymentmethod = st.sidebar.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)
monthlycharges = st.sidebar.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0)
totalcharges = st.sidebar.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=2500.0)

# Create dataframe for model input
input_data = pd.DataFrame({
    "gender": [gender],
    "SeniorCitizen": [senior],
    "Partner": [partner],
    "Dependents": [dependents],
    "tenure": [tenure],
    "PhoneService": [phoneservice],
    "MultipleLines": [multiplelines],
    "InternetService": [internetservice],
    "OnlineSecurity": [onlinesecurity],
    "OnlineBackup": [onlinebackup],
    "DeviceProtection": [deviceprotection],
    "TechSupport": [techsupport],
    "StreamingTV": [streamingtv],
    "StreamingMovies": [streamingmovies],
    "Contract": [contract],
    "PaperlessBilling": [paperlessbilling],
    "PaymentMethod": [paymentmethod],
    "MonthlyCharges": [monthlycharges],
    "TotalCharges": [totalcharges]
})

# 🧹 Type-safe preprocessing
try:
    # Replace blanks with NaN
    input_data = input_data.replace([' ', ''], np.nan)

    # Explicitly define numeric columns
    numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

    # Convert numeric columns safely
    for col in numeric_cols:
        input_data[col] = pd.to_numeric(input_data[col], errors='coerce').fillna(0)

    # Ensure categorical columns are string type
    for col in input_data.columns:
        if col not in numeric_cols:
            input_data[col] = input_data[col].astype(str)

    # ✅ Transform data safely
    processed_input = preprocessor.transform(input_data)

except Exception as e:
    st.error(f"🚨 Error during preprocessing:\n{e}")
    st.write("🔍 Debug info — input types:")
    st.write(input_data.dtypes)
    st.stop()

# Predict Button
if st.button("🔍 Predict Churn"):
    try:
        prediction = model.predict(processed_input)[0]
        st.success(f"✅ Predicted Churn Counter: **{round(prediction, 2)}**")

        if prediction > 0.5:
            st.error("⚠️ High risk of customer churn. Consider retention offers!")
        else:
            st.info("🟢 Low risk of churn. Customer likely to stay.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.markdown("---")
