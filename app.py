
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="AI & IoT Health Monitoring",
    page_icon="❤️",
    layout="wide"
)

# Load trained Random Forest model
model = joblib.load("models/random_forest.pkl")

st.title("AI & IoT Based Health Monitoring System")

st.warning("Academic prototype only. Not for medical diagnosis.")

st.info("Manual Input Mode | IoT Not Connected")

# Input parameters
st.subheader("Enter Vital Signs")

col1, col2, col3 = st.columns(3)

with col1:
    heart_rate = st.number_input(
        "Heart Rate (BPM)", 60, 99, 78
    )

with col2:
    temperature = st.number_input(
        "Body Temperature (°C)",
        36.0, 37.5, 36.8, step=0.1
    )

with col3:
    oxygen = st.number_input(
        "Oxygen Saturation (%)",
        95.0, 100.0, 98.0, step=0.1
    )

# Predict health risk
if st.button("Predict Health Risk"):

    input_data = pd.DataFrame({
        "Heart Rate": [heart_rate],
        "Body Temperature": [temperature],
        "Oxygen Saturation": [oxygen]
    })

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Predicted Category: High Risk")
    else:
        st.success("Predicted Category: Low Risk")

    st.caption(
        "Dataset-based prediction, not a clinical assessment."
    )

# Model performance
st.divider()
st.subheader("Random Forest Performance")

a, b, c, d = st.columns(4)

a.metric("Accuracy", "69.77%")
b.metric("Precision", "99.92%")
c.metric("Recall", "42.50%")
d.metric("F1 Score", "59.64%")

# Model comparison
st.subheader("Machine Learning Model Comparison")

results = pd.read_csv("results/model_comparison.csv")

st.dataframe(results)

st.image("results/model_accuracy_comparison.png")

# Confusion matrix
st.subheader("Random Forest Confusion Matrix")

st.image("results/random_forest_confusion_matrix.png")

st.caption("Phase 2 Mini Project")
