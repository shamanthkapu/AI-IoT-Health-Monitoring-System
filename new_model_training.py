
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate
)

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

os.makedirs("results", exist_ok=True)

datasets = {
    "Full Cleaned Dataset":
        "dataset/new_cleaned_dataset.csv",

    "Temperature Filtered Dataset":
        "dataset/new_temperature_filtered.csv"
}

models = {
    "Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000)
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    ),

    "Linear SVM": make_pipeline(
        StandardScaler(),
        LinearSVC(
            max_iter=5000,
            random_state=42
        )
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=150,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ),

    "CatBoost": CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        verbose=False,
        random_seed=42,
        allow_writing_files=False
    )
}

all_results = []

for dataset_name, path in datasets.items():

    print("\nDATASET:", dataset_name)

    df = pd.read_csv(path)

    X = df[[
        "Heart Rate",
        "Body Temperature",
        "Oxygen Saturation"
    ]]

    y = df["Risk Category"]

    groups = df["Recording_ID"]

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    splits = list(cv.split(X, y, groups))

    # Check that each fold contains both classes
    for train_idx, val_idx in splits:
        if (
            y.iloc[train_idx].nunique() < 2
            or y.iloc[val_idx].nunique() < 2
        ):
            raise ValueError(
                "A fold has only one class. "
                "Recording groups need further inspection."
            )

    for name, model in models.items():

        print("\nTraining:", name, flush=True)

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

        result = {
            "Dataset": dataset_name,
            "Model": name,
            "Accuracy":
                scores["test_accuracy"].mean() * 100,
            "Balanced Accuracy":
                scores["test_balanced_accuracy"].mean() * 100,
            "Precision":
                scores["test_precision"].mean() * 100,
            "Recall":
                scores["test_recall"].mean() * 100,
            "F1 Score":
                scores["test_f1"].mean() * 100,
            "Accuracy SD":
                scores["test_accuracy"].std() * 100
        }

        all_results.append(result)

        print(
            f"Accuracy: {result['Accuracy']:.2f}%"
        )

        print(
            f"Balanced Accuracy: "
            f"{result['Balanced Accuracy']:.2f}%"
        )

        print(
            f"F1 Score: {result['F1 Score']:.2f}%"
        )

results = pd.DataFrame(all_results)

results = results.sort_values(
    "Accuracy",
    ascending=False
)

print("\nFINAL MODEL COMPARISON")
print(results.round(2).to_string(index=False))

results.to_csv(
    "results/new_model_comparison.csv",
    index=False
)

print("\nModel evaluation completed successfully!")
