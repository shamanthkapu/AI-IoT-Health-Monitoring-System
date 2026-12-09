# AI & IoT Based Health Monitoring System

## Introduction
An academic health monitoring prototype using Machine Learning
and IoT to classify health risk based on vital signs.

## Objectives
- Monitor heart rate, body temperature and oxygen saturation.
- Perform data cleaning and exploratory data analysis.
- Train and compare multiple machine learning algorithms.
- Predict health risk categories.
- Provide an interactive Streamlit dashboard.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- XGBoost and CatBoost
- Git and GitHub

## Input Features
- Heart Rate (BPM)
- Body Temperature (°C)
- Oxygen Saturation (SpO2)

## Initial Model Comparison

| Model | Accuracy |
|---|---:|
| Random Forest | 69.77% |
| Gradient Boosting | 69.75% |
| Decision Tree | 69.72% |
| Linear SVM | 62.56% |
| Logistic Regression | 62.40% |

Random Forest achieved the highest accuracy in the initial
five-model comparison.

## Model Performance
- Accuracy: 69.77%
- Precision: 99.92%
- Recall: 42.50%
- F1 Score: 59.64%

## Results

### Model Accuracy Comparison
![Model Comparison](results/model_accuracy_comparison.png)

### Confusion Matrix
![Confusion Matrix](results/random_forest_confusion_matrix.png)

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

Obtain the original dataset and place it in the dataset folder.
Datasets and trained models are not included in this repository.

Run the preprocessing and training scripts to regenerate
the required files before launching the dashboard.

## Run the Application

```bash
python -m streamlit run app.py
```

## Current Limitations
- IoT hardware integration is pending.
- The dashboard currently uses manual inputs.
- Initial model recall requires improvement.
- The model is not clinically validated.

## Future Scope
- ESP32 integration
- MAX30102 sensor integration
- Temperature sensor integration
- Real-time health monitoring
- Cloud database connectivity
- Automated health alerts
- Improved model performance

## Disclaimer
This project is an academic prototype and is not intended
for medical diagnosis.

## Project Status
Phase 2 - Initial Machine Learning Implementation.
