📌 Credit Risk Analytics & Loan Approval Prediction
📖 Project Overview

This project builds an end-to-end Machine Learning system to predict loan approval decisions using historical applicant data. The system includes data preprocessing, feature engineering, model training, hyperparameter tuning, evaluation, fairness analysis, and deployment-ready model persistence.

🚀 Features

Data cleaning & missing value handling

Feature engineering (Total Income, Loan-to-Income Ratio)

One-hot encoding for categorical variables

Logistic Regression with class imbalance handling

Hyperparameter tuning using GridSearchCV

Model evaluation using:

Confusion Matrix

Precision, Recall, F1-score

ROC-AUC

Cross-validation

Fairness analysis by demographic groups

Model persistence using joblib

Separate training & prediction scripts

🛠 Tech Stack

Python

Pandas & NumPy

Scikit-learn

Matplotlib

Joblib

📊 Model Performance

Best Logistic Regression C: 0.1

Cross-Validation AUC ≈ 0.76

Test AUC ≈ 0.74

Balanced class-weight handling

📁 Project Structure
credit-risk-ml/
│
├── data/
│   └── raw/train.csv
│
├── models/
│   ├── loan_approval_model.pkl
│   └── training_columns.pkl
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── predict.py
│
├── requirements.txt
└── README.md

▶ How to Run
1️⃣ Install dependencies
pip install -r requirements.txt

2️⃣ Train model
python src/train.py

3️⃣ Run prediction
python src/predict.py

🎯 Learning Outcomes

Binary classification modeling

Regularization & hyperparameter tuning

Handling imbalanced datasets

ROC-AUC interpretation

Model generalization via cross-validation

Production-style ML architecture