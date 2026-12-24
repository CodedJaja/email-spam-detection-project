import pandas as pd
from pathlib import Path

# Locate project folder
project_folder = Path(__file__).parent

# Locate original dataset
dataset_path = (
    project_folder / "dataset" / "enron_spam_data.csv"
)

# Load dataset
data = pd.read_csv(dataset_path)

print("Original emails:", len(data))

# Replace missing text values
data["Subject"] = data["Subject"].fillna("")
data["Message"] = data["Message"].fillna("")

# Combine subject and message
data["email"] = (
    data["Subject"] + "\n" + data["Message"]
).str.strip()

# Rename classification column
data["label"] = (
    data["Spam/Ham"].str.strip().str.lower()
)

# Keep only required columns
data = data[["email", "label"]].copy()

# Remove empty emails
data = data[data["email"] != ""]

# Remove duplicate email-label pairs
data = data.drop_duplicates(
    subset=["email", "label"]
)

# Identify emails with conflicting labels
conflicts = data.groupby("email")["label"].nunique()

conflicting_emails = conflicts[
    conflicts > 1
].index

# Remove conflicting examples
data = data[
    ~data["email"].isin(conflicting_emails)
]

# Reset row numbers
data = data.reset_index(drop=True)

# Display cleaned dataset information
print("\nCLEANED DATASET")

print("Total emails:", len(data))

print("\nClass distribution:")
print(data["label"].value_counts())

print("\nConflicting emails removed:",
      len(conflicting_emails))

# Save cleaned dataset
output_path = (
    project_folder / "dataset" / "enron_cleaned.csv"
)

data.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")