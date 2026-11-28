import numpy as np
import pandas as pd


def add_card_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-inspired features to credit card transaction data."""
    out = df.copy()

    if "Amount" in out.columns:
        # Log transform tames heavy right-skew in transaction amounts
        out["log_amount"] = np.log1p(out["Amount"].clip(lower=0))
        rolling_mean = out["Amount"].rolling(window=50, min_periods=1).mean()
        rolling_std = out["Amount"].rolling(window=50, min_periods=1).std().fillna(1.0).replace(0, 1.0)
        out["amount_zscore_50"] = (out["Amount"] - rolling_mean) / rolling_std

    if "Time" in out.columns:
        # Convert elapsed seconds into cyclical hour-of-day features
        hour = (out["Time"] // 3600) % 24
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    return out


def simulate_digital_transactions(n_rows: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic digital/UPI-style transactions with a few injected anomalies."""
    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "hour_of_day": rng.integers(0, 24, size=n_rows),
        "amount_inr": np.round(rng.lognormal(mean=6.2, sigma=1.1, size=n_rows), 2),
        "tx_count_1h": rng.poisson(lam=2.0, size=n_rows) + 1,
        "device_trust_score": np.round(rng.beta(a=8, b=2, size=n_rows), 3),
        "is_new_merchant": rng.choice([0, 1], size=n_rows, p=[0.85, 0.15]),
    })

    # Inject 10 clear high-risk digital anomalies (late-night high amount + burst velocity)
    anomaly_idx = rng.choice(n_rows, size=10, replace=False)
    df.loc[anomaly_idx, "hour_of_day"] = rng.integers(1, 5, size=10)
    df.loc[anomaly_idx, "amount_inr"] = np.round(rng.uniform(35000, 120000, size=10), 2)
    df.loc[anomaly_idx, "tx_count_1h"] = rng.integers(8, 18, size=10)
    df.loc[anomaly_idx, "device_trust_score"] = np.round(rng.uniform(0.05, 0.3, size=10), 3)

    df["log_amount_inr"] = np.log1p(df["amount_inr"])
    return df


if __name__ == "__main__":
    card_df = pd.read_csv("credit.csv").head(5000)
    card_feat = add_card_features(card_df)
    print("Engineered card columns:", [c for c in ["log_amount", "amount_zscore_50", "hour_sin", "hour_cos"] if c in card_feat.columns])

    digital_df = simulate_digital_transactions()
    print("\nSample digital transactions:")
    print(digital_df.head(5).to_string(index=False))