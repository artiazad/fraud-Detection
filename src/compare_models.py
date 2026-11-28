import numpy as np
import pandas as pd
from pyod.models.ecod import ECOD
from pyod.models.iforest import IForest
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("credit.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

fraud_rate = y_train.mean()

models = {
    "IForest": IForest(contamination=fraud_rate, random_state=42, n_jobs=-1),
    "ECOD": ECOD(contamination=fraud_rate, n_jobs=-1),
}

for name, clf in models.items():
    clf.fit(X_train_scaled)
    scores = clf.decision_function(X_test_scaled)
    preds = clf.predict(X_test_scaled)
    print(f"=== {name} ===")
    print(f"ROC-AUC: {roc_auc_score(y_test, scores):.4f}")
    print(classification_report(y_test, preds, digits=4))

# Threshold tuning example on IForest decision scores (top 0.5% highest risk scores)
iforest_scores = models["IForest"].decision_function(X_test_scaled)
thresh_995 = np.percentile(iforest_scores, 99.5)
tuned_preds = (iforest_scores >= thresh_995).astype(int)
print("=== IForest (Top 0.5% Risk Threshold) ===")
print(
    f"Precision: {precision_score(y_test, tuned_preds):.4f} | "
    f"Recall: {recall_score(y_test, tuned_preds):.4f} | "
    f"F1: {f1_score(y_test, tuned_preds):.4f}"
)