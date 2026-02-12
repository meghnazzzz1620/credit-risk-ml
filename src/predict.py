import pandas as pd
import joblib

from preprocess import preprocess_data, encode_features

# ============================================================
# LOAD MODEL + TRAINING COLUMNS
# ============================================================

model = joblib.load("models/loan_approval_model.pkl")
training_columns = joblib.load("models/training_columns.pkl")

print("Model loaded successfully.")

# ============================================================
# SIMULATED NEW APPLICANT
# ============================================================

new_applicant = {
    'Loan_ID': 'NEW001',
    'Gender': 'Male',
    'Married': 'Yes',
    'Dependents': '0',
    'Education': 'Graduate',
    'Self_Employed': 'No',
    'ApplicantIncome': 5000,
    'CoapplicantIncome': 2000,
    'LoanAmount': 150,
    'Loan_Amount_Term': 360,
    'Credit_History': 1.0,
    'Property_Area': 'Urban'
}

df_new = pd.DataFrame([new_applicant])

# ============================================================
# PREPROCESS SAME AS TRAINING
# ============================================================

df_new = preprocess_data(df_new)

df_new = encode_features(df_new, training_columns)

# ============================================================
# PREDICTION
# ============================================================

prediction = model.predict(df_new)[0]
probability = model.predict_proba(df_new)[0][1]

print("\nPrediction:", "Approved" if prediction == 1 else "Rejected")
print("Approval Probability:", round(probability, 4))
