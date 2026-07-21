import joblib

# Load the saved model
model = joblib.load("credit_model.pkl")

# Example customer data
new_customer = [[
    30,      # Age
    60000,   # Annual Income
    5000,    # Monthly Salary
    4,       # Bank Accounts
    3,       # Credit Cards
    10,      # Interest Rate
    2,       # Loans
    5,       # Delay from due date
    2,       # Delayed payments
    10000,   # Outstanding debt
    35.5,    # Credit utilization ratio
    8,       # Credit history age
    2500     # Monthly balance
]]

prediction = model.predict(new_customer)

print("Predicted Credit Score:", prediction[0])