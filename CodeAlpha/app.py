import streamlit as st
import joblib
import pandas as pd

# Load the saved model
model = joblib.load("credit_model.pkl")

st.title("Credit Scoring Model")

st.write("Enter customer details below:")

age = st.number_input("Age", min_value=18, max_value=100, value=30)

annual_income = st.number_input(
    "Annual Income",
    min_value=0,
    value=60000
)

monthly_salary = st.number_input(
    "Monthly Inhand Salary",
    min_value=0,
    value=5000
)

num_bank_accounts = st.number_input(
    "Number of Bank Accounts",
    min_value=0,
    value=4
)

num_credit_cards = st.number_input(
    "Number of Credit Cards",
    min_value=0,
    value=3
)

interest_rate = st.number_input(
    "Interest Rate",
    min_value=0,
    value=10
)

num_loans = st.number_input(
    "Number of Loans",
    min_value=0,
    value=2
)

delay_due = st.number_input(
    "Delay from Due Date",
    min_value=0,
    value=5
)

delayed_payments = st.number_input(
    "Number of Delayed Payments",
    min_value=0,
    value=2
)

outstanding_debt = st.number_input(
    "Outstanding Debt",
    min_value=0,
    value=10000
)

credit_utilization = st.number_input(
    "Credit Utilization Ratio",
    min_value=0.0,
    value=35.5
)

credit_history = st.number_input(
    "Credit History Age",
    min_value=0,
    value=8
)

monthly_balance = st.number_input(
    "Monthly Balance",
    min_value=0,
    value=2500
)

if st.button("Predict Credit Score"):

    customer_data = pd.DataFrame(
        [[
            age,
            annual_income,
            monthly_salary,
            num_bank_accounts,
            num_credit_cards,
            interest_rate,
            num_loans,
            delay_due,
            delayed_payments,
            outstanding_debt,
            credit_utilization,
            credit_history,
            monthly_balance
        ]]
    )

    prediction = model.predict(customer_data)

    st.success(
        f"Predicted Credit Score: {prediction[0]}"
    )