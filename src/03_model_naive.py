# src/03_model_naive.py
"""
STEP 3: Naive Baseline Model.
Uses last-week same-day sales as forecast. Simple but important benchmark.
Input : data/processed/features_dataset.parquet
Output: models/naive_predictions.parquet
"""
import sys
sys.path.append(".")

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from utils import ensure_dirs, FEATURES_DATA_PATH, rmspe, smape, save_figure
import matplotlib.pyplot as plt

ensure_dirs()

print("=" * 60)
print("NAIVE BASELINE MODEL")
print("=" * 60)

df = pd.read_parquet(FEATURES_DATA_PATH)
df = df.sort_values(["Store", "Date"])

# ─────────────────────────────────────────────
# TRAIN / VALIDATION SPLIT
# Time-based: last 6 weeks = validation
# ─────────────────────────────────────────────
cutoff = df["Date"].max() - pd.Timedelta(weeks=6)
train  = df[df["Date"] <= cutoff]
val    = df[df["Date"] >  cutoff]

print(f"Train: {train['Date'].min()} → {train['Date'].max()} ({len(train):,} rows)")
print(f"Val  : {val['Date'].min()}   → {val['Date'].max()}   ({len(val):,} rows)")

# ─────────────────────────────────────────────
# NAIVE PREDICTION: Sales_lag_7 (last week same day)
# ─────────────────────────────────────────────
val = val.copy()
val["Naive_Pred"] = val["Sales_lag_7"]

# Drop any NaN predictions
val.dropna(subset=["Naive_Pred"], inplace=True)

# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────
mae   = mean_absolute_error(val["Sales"], val["Naive_Pred"])
rmse  = np.sqrt(mean_squared_error(val["Sales"], val["Naive_Pred"]))
rmspe_val = rmspe(val["Sales"], val["Naive_Pred"])
smape_val = smape(val["Sales"], val["Naive_Pred"])

print("\n--- Naive Model Metrics (Validation) ---")
print(f"MAE   : {mae:,.0f}")
print(f"RMSE  : {rmse:,.0f}")
print(f"RMSPE : {rmspe_val:.4f}  ({rmspe_val*100:.2f}%)")
print(f"SMAPE : {smape_val:.2f}%")

# ─────────────────────────────────────────────
# PLOT: Actual vs Predicted (one store)
# ─────────────────────────────────────────────
sample_store = val["Store"].value_counts().index[0]
sample = val[val["Store"] == sample_store].sort_values("Date")

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(sample["Date"], sample["Sales"],       label="Actual",    color="steelblue")
ax.plot(sample["Date"], sample["Naive_Pred"],  label="Naive (lag-7)", color="coral",
        linestyle="--")
ax.set_title(f"Naive Model — Store {sample_store} (Validation Period)")
ax.set_ylabel("Sales (€)")
ax.legend()
save_figure(fig, "naive_vs_actual.png")
plt.close(fig)

# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────
results = val[["Store", "Date", "Sales", "Naive_Pred"]].copy()
results.to_parquet("models/naive_predictions.parquet", index=False)
print(f"\n[SAVED] → models/naive_predictions.parquet")
print("✅ Naive model complete.")