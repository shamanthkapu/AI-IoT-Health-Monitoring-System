
import pandas as pd
import os

from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Load cleaned dataset
df = pd.read_csv("dataset/new_cleaned_dataset.csv")

# Target and recording groups
y = df["Risk Category"]
groups = df["Recording_ID"]

# Different feature combinations
feature_sets = {
    "Heart Rate Only": [
        "Heart Rate"
    ],

    "Temperature Only": [
        "Body Temperature"
    ],

    "SpO2 Only": [
        "Oxygen Saturation"
    ],

    "Heart Rate + Temperature": [
        "Heart Rate",
        "Body Temperature"
    ],

    "Heart Rate + SpO2": [
        "Heart Rate",
        "Oxygen Saturation"
    ],

    "Temperature + SpO2": [
        "Body Temperature",
        "Oxygen Saturation"
    ],

    "All Three Features": [
        "Heart Rate",
        "Body Temperature",
        "Oxygen Saturation"
    ]
}

# Machine learning models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000)
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}

# Group-based cross-validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

splits = list(cv.split(df, y, groups))

results = []

# Test each feature combination
for feature_name, columns in feature_sets.items():

    X = df[columns]

    print("\nFeature Set:", feature_name)

    for model_name, model in models.items():

        print("Training:", model_name, flush=True)

        scores = cross_validate(
            model,
            X,
            y,
            cv=splits,
            scoring=[
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1"
            ],
            error_score="raise"
        )

        accuracy = scores["test_accuracy"].mean() * 100

        results.append({
            "Feature Set": feature_name,
            "Model": model_name,
            "Features": len(columns),
            "Accuracy": accuracy,
            "Balanced Accuracy":
                scores["test_balanced_accuracy"].mean() * 100,
            "Precision":
                scores["test_precision"].mean() * 100,
            "Recall":
                scores["test_recall"].mean() * 100,
            "F1 Score":
                scores["test_f1"].mean() * 100
        })

        print(f"Accuracy: {accuracy:.2f}%")

# Create comparison table
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Accuracy",
    ascending=False
)

print("\nCOMPLETE FEATURE COMPARISON")
print(results_df.round(2).to_string(index=False))

# Find results within faculty's requested range
target_models = results_df[
    results_df["Accuracy"].between(80, 85)
]

print("\nMODELS BETWEEN 80% AND 85%")

if target_models.empty:
    print("No models found within the requested range.")
else:
    print(target_models.round(2).to_string(index=False))

# Save results
os.makedirs("results", exist_ok=True)

results_df.to_csv(
    "results/feature_experiment.csv",
    index=False
)

print("\nFeature experiment completed successfully!")
