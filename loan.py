import streamlit as st
import pandas as pd
import pickle

# Load model
with open("loan_model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("🏦 Loan Approval Prediction")

# User Inputs
age = st.number_input("Age", min_value=18, max_value=100, value=30)

annual_income = st.number_input(
    "Annual Income",
    min_value=0,
    value=60000
)

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=850,
    value=750
)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=0,
    value=200000
)

employment_years = st.number_input(
    "Employment Years",
    min_value=0,
    value=5
)

married = st.selectbox(
    "Married",
    ["Yes", "No"]
)

education = st.selectbox(
    "Education",
    ["Graduate", "Postgraduate", "High School"]
)

if st.button("Predict"):

    new_data = pd.DataFrame({
        'age': [age],
        'annual_income': [annual_income],
        'credit_score': [credit_score],
        'loan_amount': [loan_amount],
        'employment_years': [employment_years],
        'married': [married],
        'education': [education]
    })

    try:
        prediction = model.predict(new_data)

        st.subheader("Prediction Result")

        if prediction[0] == 1:
            st.success("✅ Loan Approved")
        else:
            st.error("❌ Loan Rejected")

    except Exception as e:
        st.error(f"Error: {e}")
        st.write("Input Data:")
        st.write(new_data)
        st.write("Data Types:")
        st.write(new_data.dtypes)