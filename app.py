# ==========================================================
# CreditWise Loan Approval Prediction System
# Part 1 - Imports, Configuration, CSS & Model Loading
# ==========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ----------------------------------------------------------
# Page Configuration
# ----------------------------------------------------------

st.set_page_config(
    page_title="CreditWise Loan Approval System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------
# Load Trained Model and Scaler
# ----------------------------------------------------------

@st.cache_resource
def load_models():
    model = joblib.load("loan_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_models()

# ----------------------------------------------------------
# Custom CSS
# ----------------------------------------------------------

st.markdown("""
<style>

body{
    background:#F5F7FA;
}

.main{
    background-color:#F5F7FA;
}

.title{
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#0B5ED7;
}

.subtitle{
    text-align:center;
    color:gray;
    font-size:18px;
    margin-bottom:20px;
}

.block{
    background:white;
    padding:25px;
    border-radius:15px;
    box-shadow:0px 4px 12px rgba(0,0,0,0.10);
    margin-bottom:20px;
}

.metric-box{
    background:#EAF4FF;
    padding:18px;
    border-radius:12px;
    text-align:center;
    box-shadow:0px 2px 8px rgba(0,0,0,0.08);
}

.footer{
    text-align:center;
    color:gray;
    margin-top:30px;
}

div.stButton > button{
    width:100%;
    height:55px;
    font-size:20px;
    font-weight:bold;
    border-radius:10px;
    background:#0B5ED7;
    color:white;
}

div.stButton > button:hover{
    background:#084298;
    color:white;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------
# Header
# ----------------------------------------------------------

st.markdown(
    "<h1 class='title'>💳 CreditWise Loan Approval Prediction System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p class='subtitle'>AI Powered Loan Eligibility Prediction using Machine Learning</p>",
    unsafe_allow_html=True
)

st.markdown("---")

# ----------------------------------------------------------
# Sidebar
# ----------------------------------------------------------

with st.sidebar:

    st.image(
        "https://img.icons8.com/color/480/bank-building.png",
        width=120
    )

    st.title("CreditWise")

    st.write(
        """
This application predicts whether a loan is likely to be approved
based on the applicant's financial profile.

### Model Inputs

✔ Income

✔ Loan Details

✔ Employment

✔ Credit Score

✔ Property Area

✔ Savings

✔ Existing Loans

✔ Collateral

---
"""
    )

    st.info(
        "Fill in all details and click **Predict Loan Approval**."
    )

# ----------------------------------------------------------
# Input Section Title
# ----------------------------------------------------------

st.subheader("📝 Applicant Information")

st.write(
    "Enter the applicant's details below."
)

# ----------------------------------------------------------
# Create Two Columns
# ----------------------------------------------------------

col1, col2 = st.columns(2)
# ==========================================================
# Part 2 - Applicant Input Form
# ==========================================================

with col1:

    applicant_income = st.number_input(
        "Applicant Monthly Income (₹)",
        min_value=0.0,
        value=50000.0,
        step=1000.0
    )

    coapplicant_income = st.number_input(
        "Co-applicant Monthly Income (₹)",
        min_value=0.0,
        value=0.0,
        step=1000.0
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=80,
        value=30
    )

    dependents = st.number_input(
        "Number of Dependents",
        min_value=0,
        max_value=10,
        value=0
    )

    existing_loans = st.number_input(
        "Existing Active Loans",
        min_value=0,
        max_value=20,
        value=0
    )

    savings = st.number_input(
        "Savings (₹)",
        min_value=0.0,
        value=100000.0,
        step=10000.0
    )

    collateral_value = st.number_input(
        "Collateral Value (₹)",
        min_value=0.0,
        value=0.0,
        step=10000.0
    )

    gender = st.selectbox(
        "Gender",
        [
            "Female",
            "Male"
        ]
    )

with col2:

    loan_amount = st.number_input(
        "Loan Amount (₹)",
        min_value=10000.0,
        value=500000.0,
        step=10000.0
    )

    loan_term = st.number_input(
        "Loan Term (Months)",
        min_value=6,
        max_value=480,
        value=120
    )

    employment_status = st.selectbox(
        "Employment Status",
        [
            "Salaried",
            "Self-employed",
            "Unemployed"
        ]
    )

    employer_category = st.selectbox(
        "Employer Category",
        [
            "Government",
            "MNC",
            "Private",
            "Unemployed"
        ]
    )

    marital_status = st.selectbox(
        "Marital Status",
        [
            "Married",
            "Single"
        ]
    )

    loan_purpose = st.selectbox(
        "Loan Purpose",
        [
            "Business",
            "Car",
            "Education",
            "Home",
            "Personal"
        ]
    )

    property_area = st.selectbox(
        "Property Area",
        [
            "Rural",
            "Semiurban",
            "Urban"
        ]
    )

    credit_score = st.slider(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=700
    )

st.markdown("---")

# ==========================================================
# Derived Features
# ==========================================================

total_income = applicant_income + coapplicant_income

if total_income > 0:
    dti_ratio = loan_amount / total_income
else:
    dti_ratio = 0

dti_ratio_sq = dti_ratio ** 2
credit_score_sq = credit_score ** 2

# ==========================================================
# Preview Metrics
# ==========================================================

m1, m2, m3 = st.columns(3)

with m1:
    st.metric(
        "Total Monthly Income",
        f"₹{total_income:,.0f}"
    )

with m2:
    st.metric(
        "Debt-to-Income Ratio",
        f"{dti_ratio:.2f}"
    )

with m3:
    st.metric(
        "Credit Score",
        credit_score
    )

st.markdown("---")

# ==========================================================
# Predict Button
# ==========================================================

predict_button = st.button(
    "🔍 Predict Loan Approval"
)
# ==========================================================
# Part 3 - Feature Engineering & Prediction
# ==========================================================

if predict_button:

    # ------------------------------------------------------
    # One-Hot Encoding
    # ------------------------------------------------------

    employment_status_salaried = 1 if employment_status == "Salaried" else 0
    employment_status_self = 1 if employment_status == "Self-employed" else 0
    employment_status_unemployed = 1 if employment_status == "Unemployed" else 0

    marital_status_single = 1 if marital_status == "Single" else 0

    loan_purpose_car = 1 if loan_purpose == "Car" else 0
    loan_purpose_education = 1 if loan_purpose == "Education" else 0
    loan_purpose_home = 1 if loan_purpose == "Home" else 0
    loan_purpose_personal = 1 if loan_purpose == "Personal" else 0
    # Business is the reference category

    property_area_semiurban = 1 if property_area == "Semiurban" else 0
    property_area_urban = 1 if property_area == "Urban" else 0
    # Rural is the reference category

    gender_male = 1 if gender == "Male" else 0

    employer_category_government = 1 if employer_category == "Government" else 0
    employer_category_mnc = 1 if employer_category == "MNC" else 0
    employer_category_private = 1 if employer_category == "Private" else 0
    employer_category_unemployed = 1 if employer_category == "Unemployed" else 0

    # ------------------------------------------------------
    # DataFrame in EXACT Feature Order
    # ------------------------------------------------------

    input_data = pd.DataFrame([{
        "Applicant_Income": applicant_income,
        "Coapplicant_Income": coapplicant_income,
        "Age": age,
        "Dependents": dependents,
        "Existing_Loans": existing_loans,
        "Savings": savings,
        "Collateral_Value": collateral_value,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,

        "Employment_Status_Salaried": employment_status_salaried,
        "Employment_Status_Self-employed": employment_status_self,
        "Employment_Status_Unemployed": employment_status_unemployed,

        "Marital_Status_Single": marital_status_single,

        "Loan_Purpose_Car": loan_purpose_car,
        "Loan_Purpose_Education": loan_purpose_education,
        "Loan_Purpose_Home": loan_purpose_home,
        "Loan_Purpose_Personal": loan_purpose_personal,

        "Property_Area_Semiurban": property_area_semiurban,
        "Property_Area_Urban": property_area_urban,

        "Gender_Male": gender_male,

        "Employer_Category_Government": employer_category_government,
        "Employer_Category_MNC": employer_category_mnc,
        "Employer_Category_Private": employer_category_private,
        "Employer_Category_Unemployed": employer_category_unemployed,
    }])

    # Ensure exact column order
    expected_columns = [
        "Applicant_Income",
        "Coapplicant_Income",
        "Age",
        "Dependents",
        "Existing_Loans",
        "Savings",
        "Collateral_Value",
        "Loan_Amount",
        "Loan_Term",
        "Employment_Status_Salaried",
        "Employment_Status_Self-employed",
        "Employment_Status_Unemployed",
        "Marital_Status_Single",
        "Loan_Purpose_Car",
        "Loan_Purpose_Education",
        "Loan_Purpose_Home",
        "Loan_Purpose_Personal",
        "Property_Area_Semiurban",
        "Property_Area_Urban",
        "Gender_Male",
        "Employer_Category_Government",
        "Employer_Category_MNC",
        "Employer_Category_Private",
        "Employer_Category_Unemployed",
    ]

    input_data = input_data[expected_columns]

    # ------------------------------------------------------
    # Scale Features
    # ------------------------------------------------------
    print(input_data.columns.tolist())
    print(input_data.shape)
    scaled_data = scaler.transform(input_data)

    # ------------------------------------------------------
    # Prediction
    # ------------------------------------------------------

    prediction = model.predict(scaled_data)[0]
    st.write("Prediction:", prediction)

    if hasattr(model, "predict_proba"):
       st.write("Predict Proba:", model.predict_proba(scaled_data))

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(scaled_data)[0][1]
    else:
        probability = 0.50

    probability_percent = probability * 100

    st.markdown("---")
    st.subheader("📊 Prediction Result")
    # ==========================================================
# Part 4 - Display Results, Recommendations & Footer
# ==========================================================

    # -------------------------------
    # Prediction Output
    # -------------------------------

    if prediction == 1:

        st.success("🎉 Congratulations! Loan is likely to be APPROVED.")

        st.progress(min(probability, 1.0))

        st.metric(
            label="Approval Probability",
            value=f"{probability_percent:.2f}%"
        )

    else:

        st.error("❌ Loan is likely to be REJECTED.")

        st.progress(max(0.0, 1 - probability))

        st.metric(
            label="Approval Probability",
            value=f"{probability_percent:.2f}%"
        )

    st.markdown("---")

    # -------------------------------
    # Risk Level
    # -------------------------------

    if probability_percent >= 80:
        risk = "🟢 Low Risk"
    elif probability_percent >= 60:
        risk = "🟡 Moderate Risk"
    elif probability_percent >= 40:
        risk = "🟠 High Risk"
    else:
        risk = "🔴 Very High Risk"

    st.subheader("Risk Assessment")
    st.info(risk)

    # -------------------------------
    # Recommendations
    # -------------------------------

    st.subheader("💡 Personalized Recommendations")

    recommendations = []

    if credit_score < 650:
        recommendations.append(
            "Improve your credit score by paying EMIs and credit card bills on time."
        )

    if existing_loans > 2:
        recommendations.append(
            "Reduce your existing loans before applying."
        )

    if dti_ratio > 10:
        recommendations.append(
            "Your Debt-to-Income ratio is high. Lower the loan amount or increase income."
        )

    if savings < loan_amount * 0.20:
        recommendations.append(
            "Increase your savings to improve financial stability."
        )

    if collateral_value < loan_amount * 0.50:
        recommendations.append(
            "Providing higher collateral may improve approval chances."
        )

    if employment_status == "Unemployed":
        recommendations.append(
            "Stable employment significantly increases approval probability."
        )

    if age < 21:
        recommendations.append(
            "Applicants with a longer employment history generally receive better evaluations."
        )

    if len(recommendations) == 0:
        st.success(
            "✅ Excellent financial profile! No major weaknesses detected."
        )
    else:
        for item in recommendations:
            st.write("✔", item)

    st.markdown("---")

    # -------------------------------
    # Applicant Summary
    # -------------------------------

    st.subheader("📋 Application Summary")

    summary = pd.DataFrame({
        "Field": [
            "Applicant Income",
            "Co-applicant Income",
            "Loan Amount",
            "Loan Term",
            "Age",
            "Dependents",
            "Savings",
            "Collateral",
            "Credit Score",
            "Debt-to-Income Ratio"
        ],
        "Value": [
            f"₹{applicant_income:,.0f}",
            f"₹{coapplicant_income:,.0f}",
            f"₹{loan_amount:,.0f}",
            f"{loan_term} Months",
            age,
            dependents,
            f"₹{savings:,.0f}",
            f"₹{collateral_value:,.0f}",
            credit_score,
            f"{dti_ratio:.2f}"
        ]
    })

    st.dataframe(summary, use_container_width=True)

# ==========================================================
# Footer
# ==========================================================

st.markdown("---")

st.markdown(
    """
<div style='text-align:center; color:gray;'>

<h4>💳 CreditWise Loan Approval System</h4>

Developed using <b>Python</b>, <b>Machine Learning</b>, and <b>Streamlit</b>.

© 2026 CreditWise. All Rights Reserved.

</div>
""",
    unsafe_allow_html=True
)