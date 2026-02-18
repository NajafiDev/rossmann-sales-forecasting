# src/04_model_sarima.py
"""
STEP 4: SARIMA Model for time series forecasting.
Runs on a single store for demo (SARIMA doesn't scale to 1000+ stores easily).
Input : data/processed/final_dataset.parquet
Output: models/sarima_predictions.parquet
"""
import sys
sys.path.append(".")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from utils import ensure_dirs, PROCESSED_DATA_PATH, rmspe, smape, save_figure

ensure_dirs()

print("=" * 60)
print("SARIMA MODEL")
print("=" * 60)

df = pd.read_parquet(PROCESSED_DATA_PATH)

# ─────────────────────────────────────────────
# SELECT ONE STORE (store 2 — busiest and complete data)
# ─────────────────────────────────────────────
STORE_ID = 2
store_df = df[df["Store"] == STORE_ID].copy()
store_df = store_df.sort_values("Date").set_index("Date")

# Aggregate to daily (already daily, just make sure)
daily_sales = store_df["Sales"].asfreq("D").fillna(method="ffill") # type: ignore

print(f"Store {STORE_ID} — {len(daily_sales)} days of data")
print(f"Date: {daily_sales.index.min()} → {daily_sales.index.max()}")

# ─────────────────────────────────────────────
# ACF / PACF PLOTS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(12, 6))
plot_acf(daily_sales,  lags=50, ax=axes[0])
plot_pacf(daily_sales, lags=50, ax=axes[1])
axes[0].set_title(f"ACF — Store {STORE_ID}")
axes[1].set_title(f"PACF — Store {STORE_ID}")
save_figure(fig, "sarima_acf_pacf.png")
plt.close(fig)

# ─────────────────────────────────────────────
# TRAIN / VAL SPLIT
# ─────────────────────────────────────────────
cutoff = daily_sales.index.max() - pd.Timedelta(weeks=6)
train_s = daily_sales[daily_sales.index <= cutoff]
val_s   = daily_sales[daily_sales.index >  cutoff]

print(f"\nTrain: {train_s.index.min()} → {train_s.index.max()}")
print(f"Val  : {val_s.index.min()}   → {val_s.index.max()}")

# ─────────────────────────────────────────────
# FIT SARIMA(1,1,1)(1,1,1,7) — weekly seasonality
# ─────────────────────────────────────────────
print("\nFitting SARIMA(1,1,1)(1,1,1,7) — this may take 1-2 minutes...")

model = SARIMAX(
    train_s,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 7),   # weekly seasonality
    enforce_stationarity=False,
    enforce_invertibility=False
)
result = model.fit(disp=False)

print(result.summary()) # type: ignore

# ─────────────────────────────────────────────
# FORECAST
# ─────────────────────────────────────────────
forecast_steps = len(val_s)
forecast = result.get_forecast(steps=forecast_steps) # type: ignore
pred_mean = forecast.predicted_mean
pred_ci   = forecast.conf_int()

# Align index
pred_mean.index = val_s.index

# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────
mae       = mean_absolute_error(val_s, pred_mean)
rmse      = np.sqrt(mean_squared_error(val_s, pred_mean))
rmspe_val = rmspe(val_s, pred_mean)
smape_val = smape(val_s, pred_mean)

print("\n--- SARIMA Metrics (Validation, Store 1) ---")
print(f"MAE   : {mae:,.0f}")
print(f"RMSE  : {rmse:,.0f}")
print(f"RMSPE : {rmspe_val:.4f}  ({rmspe_val*100:.2f}%)")
print(f"SMAPE : {smape_val:.2f}%")

# ─────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
# Show last 90 days of training for context
ax.plot(train_s[-90:].index, train_s[-90:],    label="Train",    color="steelblue")
ax.plot(val_s.index,         val_s,             label="Actual",   color="steelblue",
        linestyle="--")
ax.plot(pred_mean.index,     pred_mean,         label="SARIMA",   color="coral")
ax.fill_between(pred_mean.index,
                pred_ci.iloc[:, 0],
                pred_ci.iloc[:, 1],
                color="coral", alpha=0.2, label="95% CI")
ax.set_title(f"SARIMA Forecast — Store {STORE_ID}")
ax.set_ylabel("Sales (€)")
ax.legend()
save_figure(fig, "sarima_forecast.png")
plt.close(fig)

# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────
results = pd.DataFrame({
    "Store": STORE_ID,
    "Date": val_s.index,
    "Sales": val_s.values,
    "SARIMA_Pred": pred_mean.values
})
results.to_parquet("models/sarima_predictions.parquet", index=False)
print(f"\n[SAVED] → models/sarima_predictions.parquet")
print("✅ SARIMA model complete.")