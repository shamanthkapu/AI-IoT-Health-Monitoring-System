
import pandas as pd

# Load new dataset
df = pd.read_csv("dataset/Human_vital_signs_R.csv")

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

print("Original dataset shape:", df.shape)

# Identify recording sequences before removing rows
df["Recording_ID"] = (
    df["Unnamed: 0"].diff().lt(0).cumsum()
)

# Remove duplicates within each recording
df = df.drop_duplicates()

# Select required columns
df = df[[
    "Recording_ID",
    "HR (BPM)",
    "TEMP (*C)",
    "SpO2 (%)",
    "OUTPUT"
]].copy()

# Rename columns
df = df.rename(columns={
    "HR (BPM)": "Heart Rate",
    "TEMP (*C)": "Body Temperature",
    "SpO2 (%)": "Oxygen Saturation",
    "OUTPUT": "Risk Category"
})

# Remove missing values in selected columns
df = df.dropna()

# Remove invalid oxygen saturation values
df = df[
    df["Oxygen Saturation"].between(0, 100)
]

# Encode target labels
df["Risk Category"] = (
    df["Risk Category"].str.strip().map({
        "Normal": 0,
        "Abnormal": 1
    })
)

df = df.dropna(subset=["Risk Category"])
df["Risk Category"] = df["Risk Category"].astype(int)

# Report suspicious temperature readings
suspect = ~df["Body Temperature"].between(30, 43)

print("\nSuspicious temperature records:")
print(suspect.sum())

# Save separate temperature sensitivity dataset
df.loc[~suspect].to_csv(
    "dataset/new_temperature_filtered.csv",
    index=False
)

# Display cleaned dataset information
print("\nCleaned dataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nClass distribution:")
print(df["Risk Category"].value_counts())

print("\nRecording groups:")
print(df["Recording_ID"].nunique())

print("\nStatistical summary:")
print(df.describe())

# Save cleaned dataset
df.to_csv(
    "dataset/new_cleaned_dataset.csv",
    index=False
)

print("\nData preprocessing completed successfully!")
