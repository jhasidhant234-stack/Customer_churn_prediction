# 📊 Customer Churn Prediction

An end-to-end Machine Learning project for predicting customer churn using the IBM Telco Customer Churn dataset.

The project follows a complete Data Science workflow including data cleaning, exploratory data analysis (EDA), preprocessing, model training, evaluation, and visualization.

---

# Project Overview

Customer churn is one of the biggest challenges faced by subscription-based companies. Predicting customers who are likely to leave helps businesses take proactive retention measures.

This project aims to build a machine learning pipeline capable of accurately predicting whether a customer will churn.

---

# Dataset

**Dataset:** IBM Telco Customer Churn Dataset

The dataset contains **7,043 customer records** with demographic information, account information, services subscribed, billing information, and churn status.

Target Variable:

```
Churn Label
```

Values:

- Yes
- No

---

# Project Structure

```
Customer-Churn-Prediction/
│
├── plots/
│
├── reports/
│
├── models/
│
├── dataloader.py
├── datacleaner.py
├── eda_analysis.py
├── model.py
├── evaluation.py
├── main.py
│
├── eda_analysis.ipynb
│
├── Telco-Customer-Churn.csv
│
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- XGBoost
- Joblib
- Jupyter Notebook

---

# Machine Learning Workflow

```
Load Dataset
      │
      ▼
Data Cleaning
      │
      ▼
Exploratory Data Analysis
      │
      ▼
Preprocessing
      │
      ▼
Train/Test Split
      │
      ▼
Model Training
      │
      ▼
Model Evaluation
      │
      ▼
Best Model Selection
```

---

# Data Cleaning

Performed the following preprocessing steps:

- Removed duplicate rows
- Checked missing values
- Converted incorrect data types
- Removed leakage columns
- Converted categorical variables
- Prepared target variable
- Checked class balance

---

# Exploratory Data Analysis

EDA includes:

- Dataset Information
- Missing Value Analysis
- Duplicate Analysis
- Feature Summary
- Class Distribution
- Numerical Distribution
- KDE Plots
- Boxplots
- Violin Plots
- Outlier Detection
- Countplots
- Percentage Bar Charts
- Correlation Heatmap
- Pairplot

All visualizations are automatically saved inside:

```
plots/
```

---

# Important Business Insights

## Contract Type

- Month-to-month customers have the highest churn.
- Two-year contract customers have the lowest churn.

---

## Tech Support

Customers without Tech Support churn significantly more.

---

## Online Security

Customers lacking Online Security have a higher probability of leaving.

---

## Online Backup

Customers without Online Backup are more likely to churn.

---

## Device Protection

Customers without Device Protection churn more frequently.

---

## Payment Method

Electronic Check users exhibit the highest churn rate.

Customers paying through automatic bank transfer or credit card have much lower churn.

---

## Paperless Billing

Customers using paperless billing show relatively higher churn.

---

## Internet Service

Fiber Optic customers churn considerably more than DSL customers.

---

## Streaming Services

Streaming TV and Streaming Movies have comparatively little influence on churn.

---

# Models Used

The following machine learning models are trained.

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

---

# Evaluation Metrics

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix
- ROC Curve

---

# Output Generated

## Models

```
models/

logistic_regression.pkl
decision_tree.pkl
random_forest.pkl
xgboost.pkl
```

---

## Reports

```
reports/

model_comparison.csv
```

---

## Plots

Examples:

```
plots/

churn_distribution.png
contract_vs_churn.png
payment_method_vs_churn.png
tech_support_vs_churn.png
online_security_vs_churn.png
online_backup_vs_churn.png
device_protection_vs_churn.png
paperless_billing_vs_churn.png
internet_service_vs_churn.png

tenure_distribution.png
monthly_charges_distribution.png
total_charges_distribution.png

tenure_boxplot.png
monthly_charges_boxplot.png

correlation_heatmap.png
pairplot.png
```

---

# How to Run

Clone the repository

```bash
git clone https://github.com/jhasidhant234-stack/Customer_churn_prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run

```bash
python main.py
```




## Performance Summary

The model evaluation results on the test set are summarized below:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 79.32% | 62.31% | 56.15% | 59.07% | **0.8345** |
| **Random Forest** | 78.75% | 62.46% | 50.27% | 55.70% | **0.8150** |
| **Decision Tree** | 71.14% | 46.06% | 50.00% | 47.95% | **0.6448** |


---

# Future Improvements

- Hyperparameter Tuning
- Cross Validation
- LightGBM
- CatBoost
- SHAP Explainability
- Feature Engineering
- Streamlit Dashboard
- Docker Deployment
- CI/CD Pipeline

---




# Author

**Sidhant Jha**

B.Tech Artificial Intelligence & Machine Learning

---

# License

This project is licensed under the MIT License.
