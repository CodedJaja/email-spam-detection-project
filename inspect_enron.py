
import pandas as pd
from pathlib import Path

# Locate the Enron dataset
project_folder = Path(__file__).parent

dataset_path = (
    project_folder / "dataset" / "enron_spam_data.csv"
)

# Check whether the file exists
if not dataset_path.exists():
    raise FileNotFoundError(
        "Enron dataset not found. Check the file location."
    )

# Load the first five records
data = pd.read_csv(dataset_path, nrows=5)

# Display dataset information
print("\nDATASET COLUMNS:")
print(data.columns.tolist())

print("\nFIRST FIVE EMAILS:")
print(data.to_string())

# Check the total number of records
full_data = pd.read_csv(dataset_path)

print("\nTOTAL EMAILS:")
print(len(full_data))

# Check the distribution of labels
print("\nEMAIL CLASS DISTRIBUTION:")
print(full_data["Spam/Ham"].value_counts())

# Check missing values
print("\nMISSING VALUES:")
print(full_data.isnull().sum())
