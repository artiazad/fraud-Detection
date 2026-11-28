import numpy as np
from pyod.models.combination import average
from pyod.models.ecod import ECOD
from pyod.models.iforest import IForest
from pyod.utils.utility import standardizer

from features import simulate_digital_transactions

# 1. Generate simulated digital transactions (includes 10 injected high-risk rows)
df = simulate_digital_transactions(n_rows=500, seed=42)

feature_cols = [
    "hour_of_day",
    "amount_inr",
    "log_amount_inr",
    "tx_count_1h",
    "device_trust_score",
    "is_new_merchant",
]
X = df[feature_cols]

# 2. Fit two complementary PyOD detectors (unsupervised)
iforest = IForest(contamination=0.02, random_state=42, n_jobs=-1)
ecod = ECOD(contamination=0.02, n_jobs=-1)

iforest.fit(X)
ecod.fit(X)

# 3. Combine standardized scores using PyOD's combination utility
raw_scores = np.column_stack([
    iforest.decision_function(X),
    ecod.decision_function(X),
])
_, norm_scores = standardizer(raw_scores, raw_scores)

df["iforest_score"] = np.round(iforest.decision_function(X), 4)
df["ecod_score"] = np.round(ecod.decision_function(X), 4)
df["ensemble_risk_score"] = np.round(average(norm_scores), 4)
df["flagged_by_iforest"] = iforest.predict(X)

# 4. Show top 12 highest-risk digital transactions
top_risky = df.sort_values(by="ensemble_risk_score", ascending=False).head(12)
print("Top 12 Highest-Risk Digital Transactions:")
print(
    top_risky[[
        "hour_of_day",
        "amount_inr",
        "tx_count_1h",
        "device_trust_score",
        "is_new_merchant",
        "ensemble_risk_score",
        "flagged_by_iforest",
    ]].to_string(index=True)
)

df.to_csv("digital_scored.csv", index=False)
print("\nSaved digital scores to digital_scored.csv")
