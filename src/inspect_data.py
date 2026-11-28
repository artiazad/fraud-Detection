import pandas as pd
import pyod

df = pd.read_csv("credit.csv")
print("PyOD version:", pyod.__version__)
print("Shape (rows, cols):", df.shape)
print("Columns:", list(df.columns))
if "Class" in df.columns:
    print("Class counts:\n", df["Class"].value_counts())
    print("Fraud rate (%):", round(df["Class"].mean() * 100, 4))