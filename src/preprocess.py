import pandas as pd

def preprocess_data(df):
    categorical_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed']

    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())
    df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].median())
    df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].median())

    df['Total_Income'] = df['ApplicantIncome'] + df['CoapplicantIncome']
    df['Loan_to_Income_Ratio'] = df['LoanAmount'] / df['Total_Income']

    df = df.drop(columns=['Loan_ID'], errors='ignore')

    return df


def encode_features(df, training_columns=None):
    df = pd.get_dummies(df, drop_first=True)

    if training_columns is not None:
        df = df.reindex(columns=training_columns, fill_value=0)

    return df
