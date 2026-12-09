
import pandas as pd
import matplotlib.pyplot as plt
import os
import time
import seaborn as sns
import joblib

from sklearn.metrics import confusion_matrix

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load cleaned dataset
df = pd.read_csv("dataset/cleaned_dataset.csv")

# 2. Separate input features and target
X = df[[
    "Heart Rate",
    "Body Temperature",
    "Oxygen Saturation"
]]

y = df["Risk Category"]

# 3. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Define machine learning models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=10,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    ),

    "Linear SVM": make_pipeline(
        StandardScaler(),
        LinearSVC(max_iter=5000, random_state=42)
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        random_state=42
    )
}

# 5. Train and evaluate each model
results = []

for name, model in models.items():

    print("\nTraining:", name, flush=True)

    start = time.time()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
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

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"F1 Score: {f1 * 100:.2f}%")

# 6. Create comparison table
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\nMODEL COMPARISON RESULTS")
print(results_df.round(2).to_string(index=False))

# 7. Majority class baseline
baseline = y_test.value_counts(
    normalize=True
).max() * 100

print(f"\nBaseline Accuracy: {baseline:.2f}%")

# 8. Save comparison results
os.makedirs("results", exist_ok=True)

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

# 9. Generate accuracy comparison graph
plt.figure(figsize=(10, 6))

bars = plt.bar(
    results_df["Model"],
    results_df["Accuracy"],
    color="steelblue"
)

plt.bar_label(bars, fmt="%.2f%%")

plt.axhline(
    baseline,
    color="red",
    linestyle="--",
    label="Majority Class Baseline"
)

plt.title("Machine Learning Model Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 110)
plt.xticks(rotation=20)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/model_accuracy_comparison.png",
    dpi=300
)

plt.close()

print("\nModel training completed!")
print("Comparison results saved successfully.")

# ---------- CONFUSION MATRICES ----------

os.makedirs("models", exist_ok=True)

for name, model in models.items():

    # Predict using trained model
    y_pred = model.predict(X_test)

    # Generate confusion matrix
    cm = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low Risk", "High Risk"],
        yticklabels=["Low Risk", "High Risk"]
    )

    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"results/{filename}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # Save trained model
    joblib.dump(
        model,
        f"models/{filename}.pkl"
    )

    print(f"\n{name} Confusion Matrix:")
    print(cm)

print("\nAll confusion matrices generated!")
print("All trained models saved successfully!")
