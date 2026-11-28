# Credit & Digital Transaction Fraud Detection

https://fraud-detection-wqhx6u8k4ekw42mbapl82w.streamlit.app/

An anomaly detection project using Python, PyOD (`IForest`, `ECOD`), Scikit-learn, and Streamlit to score credit card transactions and simulate digital (UPI-style) payments.

## Folder Structure

- `app.py` — Streamlit dashboard for viewing credit scores and running digital payment simulations
- `credit.csv` — Credit card dataset
- `requirements.txt` — Required Python packages
- `src/features.py` — Feature engineering and digital transaction generator
- `src/compare_models.py` — Comparison between `IForest` and `ECOD`
- `src/predict.py` — Batch scoring and score ensembling
- `src/score_digital.py` — Scoring script for simulated digital transactions

## What I Built & Results

- Trained an `IForest` model on credit card transactions (`0.9543` ROC-AUC on the test split) and compared it with `ECOD`.
- Standardized and averaged anomaly scores across models for batch risk scoring.
- Created a digital transaction generator (`amount_inr`, `tx_count_1h`, `device_trust_score`, `is_new_merchant`) to test unusual payment patterns.
- Built a two-tab Streamlit app (`app.py`) to inspect high-risk transactions interactively.
## How to Run
1. Create and activate a virtual environment, then install dependencies:
   ```bash
   pip install -r requirements.txt