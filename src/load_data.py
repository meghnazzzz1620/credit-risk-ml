import pandas as pd

# Load dataset
file_path = "data/raw/train.csv"
df = pd.read_csv(file_path)

# Display first 5 rows
print("First 5 rows of dataset:")
print(df.head())

# Display basic info
print("\nDataset Information:")
print(df.info())

# Display summary statistics
print("\nSummary Statistics:")
print(df.describe())
print("\nMissing Values Per Column:")
print(df.isnull().sum())
