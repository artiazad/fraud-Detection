import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pyod.models.combination import average
from pyod.models.ecod import ECOD
from pyod.utils.utility import standardizer

from src.features import simulate_digital_transactions

st.set_page_config(page_title="Credit & Digital Fraud Detector", layout="wide")
st.title("Fraud Detection for Credit & Digital Transactions")
st.caption("Powered by PyOD (`IForest`, `ECOD`, score standardization & ensembling)")

tab1, tab2 = st.tabs(["Credit Card Batch Scores", "Digital Transaction Simulator"])

#  1: Inspect scored credit card batch ---
with tab1:
    st.subheader("Credit Card Transaction Risk Scoring")
    try:
        scored_df = pd.read_csv("scored_transactions.csv")
        top_n = st.slider("Number of highest-risk transactions to display", min_value=5, max_value=50, value=10)

        col1, col2, col3 = st.columns(3)
        col1.metric("Batch Rows Scored", f"{len(scored_df):,}")
        col2.metric("IForest Flagged (Class 1)", int(scored_df["iforest_flag"].sum()) if "iforest_flag" in scored_df.columns else 0)
        if "actual_class" in scored_df.columns:
            col3.metric("Known Fraud in Batch", int(scored_df["actual_class"].sum()))

        sort_col = "ensemble_score" if "ensemble_score" in scored_df.columns else scored_df.columns[-1]
        preview_cols = [
            c for c in ["Time", "Amount", "iforest_score", "iforest_flag", "ensemble_score", "actual_class"]
            if c in scored_df.columns
        ]
        st.dataframe(
            scored_df.sort_values(by=sort_col, ascending=False).head(top_n)[preview_cols],
            use_container_width=True,
        )
    except FileNotFoundError:
        st.info("Run `python src/predict.py` first to generate `scored_transactions.csv`.")

#2: Simulate & score digital transactions ---
with tab2:
    st.subheader("Digital / UPI-Style Transaction Risk Scoring")
    n_tx = st.slider("Simulated transactions count", min_value=100, max_value=2000, value=500, step=100)
    contamination = st.slider("Expected anomaly ratio (contamination)", min_value=0.005, max_value=0.10, value=0.02, step=0.005)

    if st.button("Run Digital Fraud Scoring"):
        df_dig = simulate_digital_transactions(n_rows=n_tx, seed=42)
        feat_cols = [
            "hour_of_day",
            "amount_inr",
            "log_amount_inr",
            "tx_count_1h",
            "device_trust_score",
            "is_new_merchant",
        ]
        X_dig = df_dig[feat_cols]

        iforest = joblib.load("src/iforest_model.joblib")["model"] if False else None
        from pyod.models.iforest import IForest

        m_if = IForest(contamination=contamination, random_state=42, n_jobs=-1).fit(X_dig)
        m_ec = ECOD(contamination=contamination, n_jobs=-1).fit(X_dig)

        raw = np.column_stack([m_if.decision_function(X_dig), m_ec.decision_function(X_dig)])
        _, norm = standardizer(raw, raw)

        df_dig["iforest_score"] = np.round(m_if.decision_function(X_dig), 4)
        df_dig["ecod_score"] = np.round(m_ec.decision_function(X_dig), 4)
        df_dig["ensemble_risk_score"] = np.round(average(norm), 4)
        df_dig["flagged"] = m_if.predict(X_dig)

        st.dataframe(
            df_dig.sort_values(by="ensemble_risk_score", ascending=False).head(15),
            use_container_width=True,
        )