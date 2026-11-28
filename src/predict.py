import joblib
import numpy as np
import pandas as pd
from pyod.models.combination import average
from pyod.models.ecod import ECOD
from pyod.utils.utility import standardizer

# 1. Load saved IForest bundle from Step 3
bundle = joblib.load("src/iforest_model.joblib")
scaler = bundle["scaler"]
iforest = bundle["model"]

# 2. Load credit.csv and score a sample batch (e.g., last 1,000 rows as "incoming" transactions)
df = pd.read_csv("credit.csv")
has_label = "Class" in df.columns
X_sample = df.drop(columns=["Class"]) if has_label else df
X_batch = X_sample.tail(1000).copy()
X_batch_scaled = scaler.transform(X_batch)

# 3. Get IForest anomaly scores & flags (0 = normal, 1 = anomaly)
iforest_scores = iforest.decision_function(X_batch_scaled)
iforest_flags = iforest.predict(X_batch_scaled)

# 4. Optional: Combine IForest with ECOD using PyOD's score standardization + averaging
ecod = ECOD(contamination=0.002, n_jobs=-1)
ecod.fit(scaler.transform(X_sample.iloc[:-1000]))
ecod_scores = ecod.decision_function(X_batch_scaled)

# Standardize both score arrays before combining them
_, norm_scores = standardizer(
    np.column_stack([iforest_scores, ecod_scores]),
    np.column_stack([iforest_scores, ecod_scores]),
)
ensemble_score = average(norm_scores)

# 5. Build results table and print top 10 highest-risk rows
results = X_batch.copy()
results["iforest_score"] = iforest_scores
results["iforest_flag"] = iforest_flags
results["ensemble_score"] = ensemble_score
if has_label:
    results["actual_class"] = df["Class"].tail(1000).values

top_anomalies = results.sort_values(by="ensemble_score", ascending=False).head(10)
print("Top 10 Highest-Risk Transactions in Batch:")
cols_to_show = [c for c in ["Time", "Amount", "iforest_score", "iforest_flag", "ensemble_score", "actual_class"] if c in top_anomalies.columns]
print(top_anomalies[cols_to_show].to_string(index=True))

# Save scored batch to CSV for inspection or later dashboard use
results.to_csv("scored_transactions.csv", index=False)
print("\nSaved scored batch to scored_transactions.csv")