
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/human_vital_signs_dataset_2024.csv")

# Display first five rows
print("\nFirst 5 records:")
print(df.head())

# Dataset dimensions
print("\nDataset shape:")
print(df.shape)

# Column names
print("\nColumn names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset information:")
df.info()

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate records:")
print(df.duplicated().sum())

# Statistical summary
print("\nStatistical summary:")
print(df.describe())

# ---------- DATA CLEANING ----------

print("\nStarting data cleaning...")

# Remove duplicate records
df = df.drop_duplicates()

# Select required columns
columns = [
    "Heart Rate",
    "Body Temperature",
    "Oxygen Saturation",
    "Risk Category"
]

df = df[columns].copy()

# Convert input features to numeric values
for col in columns[:3]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove missing values
df = df.dropna()

# Remove extra spaces in target labels
df["Risk Category"] = df["Risk Category"].str.strip()

# Check measurement ranges
print("\nMeasurement ranges:")
print(df[columns[:3]].agg(["min", "max"]))

# Remove invalid heart rate and oxygen values
df = df[
    (df["Heart Rate"] > 0) &
    (df["Oxygen Saturation"] >= 0) &
    (df["Oxygen Saturation"] <= 100)
].copy()

# Convert target labels into numbers
df["Risk Category"] = df["Risk Category"].map({
    "Low Risk": 0,
    "High Risk": 1
})

# Check for unexpected target labels
if df["Risk Category"].isnull().any():
    raise ValueError("Unexpected risk category found")

# Save cleaned dataset
df.to_csv("dataset/cleaned_dataset.csv", index=False)

print("\nData cleaning completed successfully!")

print("\nCleaned dataset shape:")
print(df.shape)

print("\nCleaned dataset preview:")
print(df.head())

print("\nRisk category distribution:")
print(df["Risk Category"].value_counts())

print("\nCleaned dataset saved successfully!")
