
import pandas as pd
import joblib
import os
import time

from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_dataset.csv")

# Input features
X = df[[
    "Heart Rate",
    "Body Temperature",
    "Oxygen Saturation"
]]

# Target column
y = df["Risk Category"]

# Split dataset: 60% training, 20% validation, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.25,
    random_state=42,
    stratify=y_train
)

# Define models
models = {
    "Optimized Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=1.0,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ),

    "CatBoost": CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        random_seed=42,
        verbose=False,
        allow_writing_files=False
    )
}

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

results = []
best_accuracy = -1
best_model = None
best_name = ""

# Train and compare models
for name, model in models.items():

    print("\nTraining:", name, flush=True)

    start = time.time()

    model.fit(X_train, y_train)

    prediction = model.predict(X_val)

    accuracy = accuracy_score(y_val, prediction)
    precision = precision_score(
        y_val, prediction, zero_division=0
    )
    recall = recall_score(
        y_val, prediction, zero_division=0
    )
    f1 = f1_score(
        y_val, prediction, zero_division=0
    )

    duration = time.time() - start

    results.append({
        "Model": name,
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100,
        "Time (seconds)": duration
    })

    print(f"Validation Accuracy: {accuracy * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"F1 Score: {f1 * 100:.2f}%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_name = name

# Comparison results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Accuracy", ascending=False
)

print("\nMODEL OPTIMIZATION RESULTS")
print(results_df.round(2).to_string(index=False))

# Evaluate selected model on test data
test_prediction = best_model.predict(X_test)

test_accuracy = accuracy_score(
    y_test, test_prediction
)

print("\nBest Model:", best_name)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Recall: {recall_score(y_test, test_prediction) * 100:.2f}%")
print(f"Test F1 Score: {f1_score(y_test, test_prediction) * 100:.2f}%")

# Save results
results_df.to_csv(
    "results/optimization_results.csv",
    index=False
)

joblib.dump(
    best_model,
    "models/optimized_model.pkl"
)

print("\nModel optimization completed!")

if test_accuracy > 0.80:
    print("Target accuracy achieved!")
else:
    print("Target accuracy not achieved.")
