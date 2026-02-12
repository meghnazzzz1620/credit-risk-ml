import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/raw/train.csv")

# Handle missing values again (so this file works independently)
categorical_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed']
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())
df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].median())
df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].median())

# Drop Loan_ID
df = df.drop(columns=['Loan_ID'])

# Create Total Income
df['Total_Income'] = df['ApplicantIncome'] + df['CoapplicantIncome']

# Create Loan to Income Ratio
df['Loan_to_Income_Ratio'] = df['LoanAmount'] / df['Total_Income']


# Convert target variable
df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})

# Apply one-hot encoding
df = pd.get_dummies(df, drop_first=True)

print("Dataset after encoding:")
print(df.head())
print("\nShape after encoding:", df.shape)
print("\nLoan Status Distribution:")
print(df['Loan_Status'].value_counts())
print("\nLoan Status Percentage:")
print(df['Loan_Status'].value_counts(normalize=True))
