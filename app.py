import streamlit as st
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("loan_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Loan Approval Prediction")

# ------------------ Encoding Maps (MATCH TRAINING EXACTLY) ------------------

gender_map = {"Female": 0, "Male": 1}

marital_map = {"Single": 0, "Married": 1}

education_map = {"Graduate": 0, "Not Graduate": 1}

employment_map = {
    "Business": 0,
    "Salaried": 1,
    "Self-employed": 2
}

property_map = {
    "Rural": 0,
    "Semiurban": 1,
    "Urban": 2
}

loan_purpose_map = {
    "Personal": 0,
    "Home": 1,
    "Business": 2,
    "Car": 3,
    "Education": 4
}

# ------------------ Inputs ------------------

gender = st.selectbox("Gender", ["Female", "Male"])
age = st.number_input("Age", 18, 70)

marital_status = st.selectbox("Marital Status", ["Single", "Married"])
dependents = st.number_input("Dependents", 0, 5)

education = st.selectbox("Education", ["Graduate", "Not Graduate"])

employment_type = st.selectbox(
    "Employment Type",
    ["Business", "Salaried", "Self-employed"]
)

applicant_income = st.number_input("Applicant Income")
coapplicant_income = st.number_input("Coapplicant Income")

loan_amount = st.number_input("Loan Amount")
loan_term_months = st.number_input("Loan Term (Months)")

credit_score = st.number_input("Credit Score")
credit_history = st.selectbox("Credit History", [0, 1])

property_area = st.selectbox(
    "Property Area",
    ["Rural", "Semiurban", "Urban"]
)

previous_loans = st.number_input("Previous Loans")

loan_purpose = st.selectbox(
    "Loan Purpose",
    ["Personal", "Home", "Business", "Car", "Education"]
)

# Derived feature (same as training)
total_income = applicant_income + coapplicant_income

# ------------------ Prediction ------------------

if st.button("Predict Loan Status"):

    data = pd.DataFrame({
        'gender': [gender_map[gender]],
        'age': [age],
        'marital_status': [marital_map[marital_status]],
        'dependents': [dependents],
        'education': [education_map[education]],
        'employment_type': [employment_map[employment_type]],
        'applicant_income': [applicant_income],
        'coapplicant_income': [coapplicant_income],
        'loan_amount': [loan_amount],
        'loan_term_months': [loan_term_months],
        'credit_score': [credit_score],
        'credit_history': [credit_history],
        'property_area': [property_map[property_area]],
        'previous_loans': [previous_loans],
        'loan_purpose': [loan_purpose_map[loan_purpose]],
        'total_income': [total_income]
    })

    # Ensure column order EXACTLY matches training
    data = data[[
        'gender', 'age', 'marital_status', 'dependents', 'education',
        'employment_type', 'applicant_income', 'coapplicant_income',
        'loan_amount', 'loan_term_months', 'credit_score', 'credit_history',
        'property_area', 'previous_loans', 'loan_purpose', 'total_income'
    ]]

    scaled_data = scaler.transform(data)
    prediction = model.predict(scaled_data)
    if prediction[0] == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Default")
