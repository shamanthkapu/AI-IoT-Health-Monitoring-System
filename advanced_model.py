
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

# Load original dataset
df = pd.read_csv(
    "dataset/human_vital_signs_dataset_2024.csv"
)

# Encode target
y = df["Risk Category"].str.strip().map({
    "Low Risk": 0,
    "High Risk": 1
})

# Experiment 1: Three sensor features
basic_features = [
    "Heart Rate",
    "Body Temperature",
    "Oxygen Saturation"
]

# Experiment 2: Additional health features
advanced_features = basic_features + [
    "Respiratory Rate",
    "Systolic Blood Pressure",
    "Diastolic Blood Pressure",
    "Age"
]

# Cross-validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

experiments = {
    "Basic Model": basic_features,
    "Advanced Model": advanced_features
}

results = []

for name, features in experiments.items():

    print("\nTraining:", name, flush=True)

    X = df[features]

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=[
            "accuracy",
            "precision",
            "recall",
            "f1"
        ]
    )

    results.append({
        "Model": name,
        "Features": len(features),
        "Accuracy": scores["test_accuracy"].mean() * 100,
        "Precision": scores["test_precision"].mean() * 100,
        "Recall": scores["test_recall"].mean() * 100,
        "F1 Score": scores["test_f1"].mean() * 100
    })

results_df = pd.DataFrame(results)

print("\nFEATURE COMPARISON RESULTS")
print(results_df.round(2).to_string(index=False))

results_df.to_csv(
    "results/feature_comparison.csv",
    index=False
)

print("\nExperiment completed successfully!")
