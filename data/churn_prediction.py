import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_curve,
    auc
)

# =========================
# Load Dataset
# =========================
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Dataset Loaded Successfully!")

# =========================
# Data Cleaning
# =========================
df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# =========================
# Encode Target
# =========================
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# =========================
# One Hot Encoding
# =========================
df = pd.get_dummies(df, drop_first=True)

print("\nDataset Shape After Encoding:")
print(df.shape)

# =========================
# Split Data
# =========================
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# Scaling for Logistic Regression
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# Logistic Regression
# =========================
log_model = LogisticRegression(max_iter=5000)
log_model.fit(X_train_scaled, y_train)

log_pred = log_model.predict(X_test_scaled)

log_acc = accuracy_score(y_test, log_pred)

print("\n===== Logistic Regression =====")
print("Accuracy:", round(log_acc, 4))
print("Confusion Matrix:")
print(confusion_matrix(y_test, log_pred))

# =========================
# ROC Curve (SAVE IMAGE)
# =========================
y_prob = log_model.predict_proba(X_test_scaled)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.title("ROC Curve - Logistic Regression")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()

plt.savefig("outputs/roc_curve.png")
plt.close()

# =========================
# Random Forest
# =========================
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)

print("\n===== Random Forest =====")
print("Accuracy:", round(rf_acc, 4))
print("Confusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

# =========================
# Feature Importance (SAVE IMAGE)
# =========================
feat_imp = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

feat_imp = feat_imp.sort_values(by="Importance", ascending=False).head(10)

plt.figure(figsize=(8,5))
sns.barplot(x="Importance", y="Feature", data=feat_imp)
plt.title("Top 10 Important Features (Random Forest)")

plt.savefig("outputs/feature_importance.png")
plt.close()

print("\nImages saved inside 'outputs' folder successfully!")