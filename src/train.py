import joblib
import pandas as pd
from pyod.models.iforest import IForest
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load dataset
df = pd.read_csv("credit.csv")

# Separate features (X) and target label (y)
# Note: PyOD trains unsupervised (without using y during fit), and we use y only to evaluate
X = df.drop(columns=["Class"])
y = df["Class"]

# 2. Split into train and test sets (stratified so fraud ratio stays consistent)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Scale features (fit ONLY on X_train to avoid data leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Initialize and train PyOD's Isolation Forest detector
# contamination = expected anomaly rate in training data (~0.00173)
fraud_rate = y_train.mean()
clf = IForest(contamination=fraud_rate, random_state=42, n_jobs=-1)
clf.fit(X_train_scaled)

# 5. Predict on test set
# y_test_pred: 0 = normal, 1 = anomaly
# y_test_scores: higher score = more anomalous
y_test_pred = clf.predict(X_test_scaled)
y_test_scores = clf.decision_function(X_test_scaled)

# 6. Evaluate against ground-truth labels
roc_auc = roc_auc_score(y_test, y_test_scores)
print(f"Test ROC-AUC Score: {roc_auc:.4f}\n")
print("Classification Report (0 = Normal, 1 = Fraud):")
print(classification_report(y_test, y_test_pred, digits=4))

# 7. Save the trained scaler and model
joblib.dump({"scaler": scaler, "model": clf}, "src/iforest_model.joblib")
print("Saved model bundle to src/iforest_model.joblib")