
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv("dataset/new_cleaned_dataset.csv")

os.makedirs("results", exist_ok=True)

# Compare vital signs by risk category
print("\nFEATURE STATISTICS BY RISK CATEGORY")

print(df.groupby("Risk Category")[
    ["Heart Rate", "Body Temperature",
     "Oxygen Saturation"]
].agg(["min", "max", "mean", "std"]).round(2))

# Correlation analysis
print("\nCORRELATION MATRIX")

print(df.drop(columns=["Recording_ID"]).corr())

# Temperature ranges
df["Temperature Range"] = pd.cut(
    df["Body Temperature"],
    bins=[-float("inf"), 30, 35, 36, 37,
          37.5, 38, 39, 40, 43, float("inf")]
)

print("\nTEMPERATURE VS RISK CATEGORY")

print(pd.crosstab(
    df["Temperature Range"],
    df["Risk Category"]
))

# Temperature distribution graph
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="Body Temperature",
    hue="Risk Category",
    bins=60,
    element="step"
)

plt.title("Temperature Distribution by Risk Category")
plt.xlabel("Body Temperature (C)")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(
    "results/temperature_analysis.png",
    dpi=300
)

plt.close()

print("\nDataset analysis completed successfully!")
