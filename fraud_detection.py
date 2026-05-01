import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("creditcard.csv")

# Preprocessing
scaler = StandardScaler()
df['scaled_amount'] = scaler.fit_transform(df[['Amount']])
df['scaled_time'] = scaler.fit_transform(df[['Time']])
df.drop(['Amount', 'Time'], axis=1, inplace=True)

# Split data
X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Handle imbalance (undersampling)
train_data = pd.concat([X_train, y_train], axis=1)
fraud = train_data[train_data.Class == 1]
normal = train_data[train_data.Class == 0]

normal_sample = normal.sample(len(fraud))
balanced_data = pd.concat([fraud, normal_sample]).sample(frac=1, random_state=42)

X_train_bal = balanced_data.drop('Class', axis=1)
y_train_bal = balanced_data['Class']

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_bal, y_train_bal)
y_pred_lr = lr_model.predict(X_test)

print("Logistic Regression")
print(confusion_matrix(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_bal, y_train_bal)
y_pred_rf = rf_model.predict(X_test)

print("Random Forest")
print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# Feature Importance
importances = rf_model.feature_importances_
features = X.columns

feature_df = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

# Plot
plt.figure(figsize=(10,6))
plt.bar(feature_df['Feature'][:10], feature_df['Importance'][:10])
plt.xticks(rotation=45)
plt.title("Top 10 Important Features")
plt.show()