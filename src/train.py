import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score

from preprocess import preprocess_data, encode_features

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv("data/raw/train.csv")

# ============================================================
# PREPROCESS
# ============================================================

df = preprocess_data(df)

df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})

X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

X = encode_features(X)

# Save training columns for future alignment
training_columns = X.columns

# ============================================================
# TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================================
# PIPELINE
# ============================================================

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegression(max_iter=5000, class_weight='balanced'))
])

# ============================================================
# GRID SEARCH
# ============================================================

param_grid = {
    'logreg__C': [0.01, 0.1, 1, 10, 100]
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='roc_auc'
)

grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)
print("Best CV AUC:", grid.best_score_)

best_model = grid.best_estimator_

# ============================================================
# EVALUATION
# ============================================================

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print("\nTest Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nTest AUC:", roc_auc_score(y_test, y_prob))

# ============================================================
# SAVE MODEL + TRAINING COLUMNS
# ============================================================

joblib.dump(best_model, "models/loan_approval_model.pkl")
joblib.dump(training_columns, "models/training_columns.pkl")

print("\nModel and training columns saved successfully.")
