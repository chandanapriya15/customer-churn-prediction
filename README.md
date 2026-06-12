# 📊 Customer Churn Prediction System

## 📌 Project Overview
This project is a Machine Learning system that predicts whether a telecom customer will churn (leave the service). It helps identify high-risk customers and understand the key factors influencing churn.

The system is built using real-world customer data and applies multiple machine learning models to improve prediction accuracy.

---

## 📂 Dataset Information
- Dataset: Telco Customer Churn Dataset
- Total Records: 7043 customers
- Target Variable: Churn (Yes / No)

### Features include:
- Gender
- Senior Citizen
- Partner
- Dependents
- Tenure
- Phone Service
- Internet Service
- Monthly Charges
- Total Charges
- Contract Type
- Payment Method
- And other service-related features

---

## ⚙️ Project Workflow

1. Data Loading
2. Data Cleaning
   - Removed customerID
   - Converted TotalCharges to numeric
   - Handled missing values
3. Feature Engineering
   - One-hot encoding for categorical variables
4. Feature Scaling
   - StandardScaler used for Logistic Regression
5. Train-Test Split (80/20)
6. Model Training
7. Model Evaluation
8. Visualization

---

## 🤖 Machine Learning Models Used

### 1. Logistic Regression
- Baseline classification model
- Works well for binary classification
- Uses scaled features

### 2. Random Forest Classifier
- Ensemble learning model
- Captures complex patterns
- Provides feature importance scores

---

## 📈 Model Performance

| Model                | Accuracy |
|---------------------|----------|
| Logistic Regression | ~81–82%  |
| Random Forest       | ~79–85%  |

---

## 📊 Evaluation Metrics Used

- Accuracy Score
- Confusion Matrix
- ROC Curve (AUC Score)
- Feature Importance Analysis

---

## 🔍 Key Business Insights

- Tenure is the most important factor in predicting churn
- Customers with month-to-month contracts are more likely to leave
- Higher monthly charges increase churn probability
- Electronic check payment method is associated with higher churn
- Long-term contract customers are more stable

---

## 📊 Visualizations Generated

### ROC Curve
Shows model performance across different thresholds and classification capability.

### Feature Importance
Highlights the most important features affecting customer churn prediction.

---

## 🖼️ Output Images

### ROC Curve
![ROC Curve](outputs/roc_curve.png)

### Feature Importance
![Feature Importance](outputs/feature_importance.png)

---

## 🚀 How to Run This Project

### Step 1: Install dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn