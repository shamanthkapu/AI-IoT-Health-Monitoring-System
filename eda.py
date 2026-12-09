
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_dataset.csv")

# Create results folder
os.makedirs("results", exist_ok=True)

# 1. Heart Rate Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Heart Rate"], bins=40)
plt.title("Heart Rate Distribution")
plt.xlabel("Heart Rate (BPM)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("results/heart_rate.png")
plt.close()

# 2. Body Temperature Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Body Temperature"], bins=30)
plt.title("Body Temperature Distribution")
plt.xlabel("Temperature (Celsius)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("results/temperature.png")
plt.close()

# 3. Oxygen Saturation Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Oxygen Saturation"], bins=30)
plt.title("Oxygen Saturation Distribution")
plt.xlabel("SpO2 (%)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("results/oxygen_saturation.png")
plt.close()

# 4. Risk Category Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Risk Category")
plt.xticks([0, 1], ["Low Risk", "High Risk"])
plt.title("Risk Category Distribution")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig("results/risk_distribution.png")
plt.close()

# 5. Correlation Heatmap
plt.figure(figsize=(9, 6))
sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".3f",
    vmin=-1,
    vmax=1
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("results/correlation_heatmap.png")
plt.close()

print("Correlation Matrix:")
print(df.corr())

print("\nEDA completed successfully!")
print("All 5 graphs saved in the results folder.")
