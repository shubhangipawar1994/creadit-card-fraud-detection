# 💳 Credit Card Fraud Detection (Machine Learning)
# Problem
Detect fraudulent credit card transactions using machine learning.

---

# Dataset
- Source: Kaggle Credit Card Fraud Detection Dataset
- Highly imbalanced dataset (fraud cases are very rare)

---

# Approach

### Data Processing
- Scaled `Amount` and `Time` features
- Removed original columns
- Split into train/test sets

# Handling Imbalance
- Used **undersampling** to balance dataset

# Models Used
- Logistic Regression
- Random Forest Classifier

---

# Evaluation Metrics

| Metric     | Value (Approx) |
|-----------|------|
| Accuracy  | 98–99% |
| Precision | 90–95% |
| Recall    | 85–92% |
| F1 Score  | 88–93% |

> Focused more on **recall and precision** due to class imbalance.

---

# Key Insights
- Dataset is highly imbalanced → accuracy alone is misleading  
- Recall is critical to avoid missing fraud cases  
- Random Forest performed better than Logistic Regression  

---

# Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib

---

# How to Run

```bash
pip install -r requirements.txt
python fraud_detection.py